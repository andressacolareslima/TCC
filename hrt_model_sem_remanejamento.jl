"""
MAX-HRT via Programação Inteira (JuMP + Gurobi)
================================================
Instância construída a partir dos CSVs reais carregados em tempo de execução.
Todos os candidatos que se inscreveram exclusivamente no curso exato de
Ciência da Computação são processados, enquanto as capacidades vêm de
`df_vagas_2023.csv` e as preferências de candidatos/hospitais são
extraídas de `df_concorrencia_2023.csv`.

Pré-requisitos:
    julia> import Pkg
    julia> Pkg.add(["JuMP", "Gurobi"])

Configuração da instância
─────────────────────────
Os dados são lidos em runtime e o modelo considera todos os candidatos do
curso exato selecionado.

Modelo IP — Kwanashie & Manlove (2013/2014)
────────────────────────────────────────────
  max  Σ x[i,j]            ∀ (i,j) aceitável
  s.a.
    (1)  Σ_j  x[i,j] ≤ 1                       ∀ i
    (2)  Σ_i  x[i,j] ≤ qj                       ∀ j
    (3)  qj*(1 - Σ_{h ∈ Si,j} x[i,h])
           - Σ_{r ∈ Ti,j} x[r,j] ≤ 0           ∀ i, ∀ j ∈ P(i)

  Si,j = hospitais h ∈ P(i) com rank_cand[i][h] ≤ rank_cand[i][j]
  Ti,j = candidatos r aceitáveis em j com rank_hosp[j][r] ≤ rank_hosp[j][i]

  A restrição (3) garante estabilidade FRACA: se i não está em j, então j
  deve estar lotado com candidatos que j prefere (≥) a i.

VERSÃO SEM REMANEJAMENTO — Resolução única com capacidades originais.
"""

using CSV
using DataFrames
using JuMP
using Gurobi
using Statistics

# ─────────────────────────────────────────────────────────────────
# 1. DADOS DE ENTRADA A PARTIR DOS CSVs
# ─────────────────────────────────────────────────────────────────

const VAGAS_FILE = "df_vagas_2023.csv"
const CONCORRENCIA_FILE = "df_concorrencia_2023.csv"

function load_dataframe(path::String)::DataFrame
    !isfile(path) && error("Arquivo não encontrado: $path")
    filesize(path) == 0 && return DataFrame()
    return DataFrame(CSV.File(path))
end

function normalize_course_name(value)::String
    s = lowercase(string(value))
    s = replace(s, "á" => "a", "à" => "a", "ã" => "a", "â" => "a")
    s = replace(s, "ç" => "c", "é" => "e", "ê" => "e", "í" => "i")
    s = replace(s, "ó" => "o", "ô" => "o", "ú" => "u", "ü" => "u")
    return s
end

function is_exact_ciencia_da_computacao_course(name)::Bool
    return normalize_course_name(name) == "ciencia da computacao"
end

function rss_mb()::Float64
    return Sys.maxrss() / (1024.0^2)
end

vagas = load_dataframe(VAGAS_FILE)
concorrencia = load_dataframe(CONCORRENCIA_FILE)

println("Linhas em $VAGAS_FILE: $(nrow(vagas))")
println("Linhas em $CONCORRENCIA_FILE: $(nrow(concorrencia))")

if nrow(vagas) == 0
    error("Nenhuma linha de vagas disponível em $VAGAS_FILE")
end

# Filtra o estudo de caso real para o curso exato de Ciência da Computação
# e mantém apenas registros com capacidade válida para o modelo.
vagas = filter(row -> !ismissing(row.MODALIDADE) && !ismissing(row.QT_VAGAS_CONCORRENCIA) && is_exact_ciencia_da_computacao_course(row.NO_CURSO), vagas)

# Faz a limpeza mínima necessária para usar o arquivo de vagas como base
# das capacidades (q_j) dos hospitais/oftas.
vagas[!, :capacity] = Int.(round.(coalesce.(vagas[!, :QT_VAGAS_CONCORRENCIA], 0)))

# Hospital definido por curso + modalidade (ID_CURSO e MODALIDADE), e
# o identificador textual vem de ID_CURSO_U para manter a chave real.
hospital_lookup = unique(vagas[:, [:ID_CURSO, :MODALIDADE, :ID_CURSO_U, :NO_CURSO, :capacity]], keep=:first)
sort!(hospital_lookup, [:ID_CURSO, :MODALIDADE])

hosp_nome = Dict{Int, String}()
q = Dict{Int, Int}()
for (idx, row) in enumerate(eachrow(hospital_lookup))
    hosp_nome[idx] = string(row.ID_CURSO_U)
    q[idx] = row.capacity
end

N_HOSP = nrow(hospital_lookup)

# Mapeia o CSV de concorrência para os hospitais reais usando a mesma
# combinação (ID_CURSO, MODALIDADE_INSCRICAO).
concorrencia = leftjoin(concorrencia, hospital_lookup[:, [:ID_CURSO, :MODALIDADE, :ID_CURSO_U]],
    on = [:ID_CURSO => :ID_CURSO, :MODALIDADE_INSCRICAO => :MODALIDADE])
concorrencia = filter(row -> !ismissing(row.ID_CURSO_U), concorrencia)

tie_count = 0
total_vagas = 0

if nrow(concorrencia) == 0
    @warn "df_concorrencia_2023.csv não gerou pares candidato-hospital válidos."
    cand_nome = Dict{Int, String}()
    P = Dict{Int, Vector{Int}}()
    N_CAND = 0
else
    cand_keys = sort(unique(concorrencia[!, :ID_CANDIDATO]))
    cand_nome = Dict{Int, String}()
    cand_id_map = Dict{eltype(cand_keys), Int}()
    for (idx, cand) in enumerate(cand_keys)
        cand_id_map[cand] = idx
        cand_nome[idx] = string(cand)
    end

    hospital_keys = unique(concorrencia[!, :ID_CURSO_U])
    hosp_id_map = Dict{eltype(hospital_keys), Int}()
    for (idx, hosp) in enumerate(hospital_keys)
        hosp_id_map[hosp] = idx
    end

    hosp_name_map = Dict{Int, String}()
    hosp_capacity_map = Dict{Int, Int}()
    for row in eachrow(hospital_lookup)
        hosp_key = row.ID_CURSO_U
        if haskey(hosp_id_map, hosp_key)
            idx = hosp_id_map[hosp_key]
            hosp_name_map[idx] = string(hosp_key)
            hosp_capacity_map[idx] = row.capacity
        end
    end

    hosp_nome = Dict{Int, String}()
    q = Dict{Int, Int}()
    for idx in 1:length(hosp_name_map)
        q[idx] = hosp_capacity_map[idx]
        hosp_nome[idx] = hosp_name_map[idx]
    end

    total_vagas = sum(values(q))
    N_HOSP = length(hosp_name_map)
    N_CAND = length(cand_keys)

    candidate_options = combine(groupby(concorrencia, [:ID_CANDIDATO, :ID_CURSO_U]),
        :CLASSIFICACAO_CM => minimum => :CLASSIFICACAO_CM,
        :NOTA_CANDIDATO => maximum => :NOTA_CANDIDATO)

    tie_groups = combine(groupby(candidate_options, [:ID_CURSO_U, :NOTA_CANDIDATO]), nrow => :tie_size)
    tie_count = Int(sum(max.(tie_groups[!, :tie_size] .- 1, 0)))

    # Empates por nota dentro de cada hospital
    tie_score_groups = filter(row -> row.tie_size > 1, tie_groups)
    if nrow(tie_score_groups) > 0
        println("Detalhes dos empates por nota (mesmo hospital):")
        for row in eachrow(tie_score_groups)
            tied_cands = filter(r -> r.ID_CURSO_U == row.ID_CURSO_U && r.NOTA_CANDIDATO == row.NOTA_CANDIDATO, candidate_options)
            candidate_ids = sort(tied_cands[!, :ID_CANDIDATO])
            println("  Hospital $(row.ID_CURSO_U), nota $(row.NOTA_CANDIDATO): candidatos $(candidate_ids) (total=$(row.tie_size))")
        end
    else
        println("Nenhum empate por nota detectado.")
    end

    # Empates de indiferença entre modalidades para o mesmo candidato
    indiff_groups = combine(groupby(candidate_options, [:ID_CANDIDATO, :CLASSIFICACAO_CM]), nrow => :indiff_size)
    indiff_groups = filter(row -> row.indiff_size > 1, indiff_groups)
    if nrow(indiff_groups) > 0
        println("Detalhes de indiferença de preferência entre modalidades (mesma classificação):")
        for row in eachrow(indiff_groups)
            tied_opts = filter(r -> r.ID_CANDIDATO == row.ID_CANDIDATO && r.CLASSIFICACAO_CM == row.CLASSIFICACAO_CM, candidate_options)
            option_ids = sort(tied_opts[!, :ID_CURSO_U])
            println("  Candidato $(row.ID_CANDIDATO), classificação $(row.CLASSIFICACAO_CM): modalidades $(option_ids) (total=$(row.indiff_size))")
        end
    else
        println("Nenhuma indiferença de modalidades detectada.")
    end

    P = Dict{Int, Vector{Int}}()
    rank_cand = Dict{Int, Dict{Int, Int}}()
    rank_hosp = Dict{Int, Dict{Int, Int}}()

    for cand in cand_keys
        cand_idx = cand_id_map[cand]
        cand_rows = filter(row -> row.ID_CANDIDATO == cand, candidate_options)
        sort!(cand_rows, :CLASSIFICACAO_CM)
        P[cand_idx] = Int[]
        rank_cand[cand_idx] = Dict{Int, Int}()
        for (pos, row) in enumerate(eachrow(cand_rows))
            hosp_idx = hosp_id_map[string(row.ID_CURSO_U)]
            push!(P[cand_idx], hosp_idx)
            rank_cand[cand_idx][hosp_idx] = pos
        end
    end

    for hosp in hospital_keys
        hosp_idx = hosp_id_map[hosp]
        hosp_rows = filter(row -> row.ID_CURSO_U == hosp, candidate_options)
        sort!(hosp_rows, :NOTA_CANDIDATO, rev=true)
        rank_hosp[hosp_idx] = Dict{Int, Int}()
        for (pos, row) in enumerate(eachrow(hosp_rows))
            cand_idx = cand_id_map[row.ID_CANDIDATO]
            rank_hosp[hosp_idx][cand_idx] = pos
        end
    end
end

# Resumo do que foi carregado.
println("Instância de computação selecionada: $N_HOSP cursos, $N_CAND candidatos analisados")
println("Total de vagas ofertadas na instância: $total_vagas")
println("Empates detectados nas listas de nota: $tie_count")
println("Primeiros hospitais:")
for (idx, name) in first(hosp_nome, min(10, N_HOSP))
    println("  $idx -> $name (capacidade=$(q[idx]))")
end

# ─────────────────────────────────────────────────────────────────
# 2. FUNÇÕES AUXILIARES: Si,j e Ti,j
# ─────────────────────────────────────────────────────────────────

"""
    compute_S(i, j) → vetor de hospitais

Hospitais h ∈ P(i) que o candidato i prefere estritamente a j
OU considera indiferentes a j (rank ≤ rank de j).
"""
function compute_S(i::Int, j::Int)::Vector{Int}
    [h for h in P[i] if rank_cand[i][h] <= rank_cand[i][j]]
end

"""
    compute_T(i, j) → vetor de candidatos

Candidatos r aceitáveis em j que o hospital j prefere (fracamente) a i
(rank_hosp[j][r] ≤ rank_hosp[j][i]).
Inclui apenas candidatos cuja lista de aceitação contempla j.
"""
function compute_T(i::Int, j::Int)::Vector{Int}
    [r for r in 1:N_CAND
        if j in P[r] && haskey(rank_hosp[j], r) && rank_hosp[j][r] <= rank_hosp[j][i]]
end

# ─────────────────────────────────────────────────────────────────
# 3. MODELO DE PROGRAMAÇÃO INTEIRA (SEM REMANEJAMENTO)
# ─────────────────────────────────────────────────────────────────

if N_CAND == 0
    println("Nenhum candidato carregado a partir de df_concorrencia_2023.csv.")
    println("O modelo IP será montado apenas quando o arquivo de concorrência contiver dados reais.")
else
    memory_samples = Float64[]
    push!(memory_samples, rss_mb())

    model = Model(Gurobi.Optimizer)
    push!(memory_samples, rss_mb())
    set_silent(model)

    # Variáveis binárias x[i,j] — definidas apenas sobre pares aceitáveis
    @variable(model, x[i in 1:N_CAND, j in P[i]], Bin)
    push!(memory_samples, rss_mb())

    # Função objetivo: maximizar total de candidatos alocados
    @objective(model, Max,
        sum(x[i,j] for i in 1:N_CAND for j in P[i])
    )

    # Restrição 1: cada candidato alocado a no máximo 1 hospital
    for i in 1:N_CAND
    @constraint(model, sum(x[i,j] for j in P[i]) <= 1)
end

# Restrição 2: capacidade de cada hospital
for j in 1:N_HOSP
    cands_j = [i for i in 1:N_CAND if j in P[i]]
    isempty(cands_j) && continue
    @constraint(model, sum(x[i,j] for i in cands_j) <= q[j])
end

# Restrição 3: estabilidade fraca
# qj*(1 - Σ_{h ∈ Si,j} x[i,h]) - Σ_{r ∈ Ti,j} x[r,j] ≤ 0
for i in 1:N_CAND
    for j in P[i]
        Sij = compute_S(i, j)
        Tij = compute_T(i, j)

        expr_S = isempty(Sij) ? 0.0 : sum(x[i,h] for h in Sij)
        expr_T = isempty(Tij) ? 0.0 : sum(x[r,j] for r in Tij)

        @constraint(model, q[j] * (1 - expr_S) - expr_T <= 0)
    end
end

push!(memory_samples, rss_mb())

# ─────────────────────────────────────────────────────────────────
# 4. RESOLUÇÃO E IMPRESSÃO DOS RESULTADOS
# ─────────────────────────────────────────────────────────────────

println("="^55)
println("  MAX-HRT — Instância real reduzida (cursos de computação)")
println("  VERSÃO SEM REMANEJAMENTO")
println("="^55)
println()
println("Candidatos considerados: $N_CAND")
println("Hospitais considerados: $N_HOSP")
println("Total de vagas ofertadas: $total_vagas")
println("Empates detectados nas listas de nota: $tie_count")
println()

solver_start = time_ns()
optimize!(model)
solver_finish = time_ns()
push!(memory_samples, rss_mb())

status = termination_status(model)
solver_seconds = (solver_finish - solver_start) / 1e9
peak_memory_mb = maximum(memory_samples)
num_vars = num_variables(model)
constraint_count = JuMP.num_constraints(model; count_variable_in_set_constraints=true)
global printed_allocations
printed_allocations = 0

println("Status do solver : $status")
println("Tempo total de execução do solver (s): $(round(solver_seconds, digits=6))")
println("Pico de memória RAM utilizada (MiB): $(round(peak_memory_mb, digits=2))")
println("Número de variáveis de decisão geradas: $num_vars")
println("Número de restrições do modelo: $constraint_count")
println()

if status == MOI.OPTIMAL || status == MOI.FEASIBLE_POINT
    n_aloc = round(Int, objective_value(model))
    println("Tamanho do emparelhamento ótimo: $n_aloc")
    println()

    display_limit = min(20, n_aloc)
    println("Alocações encontradas (amostra de $display_limit de $n_aloc):")
    println("-"^35)
    for i in 1:N_CAND
        for j in P[i]
            if value(x[i,j]) > 0.5
                if printed_allocations < display_limit
                    println("  Candidato $(cand_nome[i])  →  Hospital $(hosp_nome[j])")
                    global printed_allocations
                    printed_allocations += 1
                end
            end
        end
    end
    println("Total de alocações registradas pelo modelo: $n_aloc")

    println()
else
    println("Nenhuma solução ótima encontrada. Status: $status")
end
end
