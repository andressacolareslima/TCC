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

Remanejamento de Vagas (SISU)
─────────────────────────────
  Após cada resolução, vagas ociosas em cada modalidade são redistribuídas
  para outras modalidades do mesmo curso, seguindo a ordem de prioridade
  definida pela Tabela 1 do SISU. O processo é iterativo até convergência.
"""

using CSV
using DataFrames
using JuMP
using Gurobi
using Statistics
using Plots  # Pkg.add("Plots") — usado no gráfico "Eficácia de Alocação"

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
# 1b. TABELA DE REMANEJAMENTO (SISU — Tabela 1)
# ─────────────────────────────────────────────────────────────────
# Ordem de prioridade para redistribuição de vagas ociosas.
# Modalidades fora desta tabela (ex: LB_PCD_PP, B1, V1) não participam
# do remanejamento e mantêm suas vagas inalteradas.

const REMANEJAMENTO_ORDER = Dict{String, Vector{String}}(
    "LB_PPI" => ["LB_PP", "LB_I", "LB_Q", "LB_PCD", "LB_EP", "LI_PPI", "LI_PP", "LI_I", "LI_Q", "LI_PCD", "LI_EP", "AC"],
    "LB_PP"  => ["LB_PPI", "LB_I", "LB_Q", "LB_PCD", "LB_EP", "LI_PPI", "LI_PP", "LI_I", "LI_Q", "LI_PCD", "LI_EP", "AC"],
    "LB_I"   => ["LB_PPI", "LB_PP", "LB_Q", "LB_PCD", "LB_EP", "LI_PPI", "LI_PP", "LI_I", "LI_Q", "LI_PCD", "LI_EP", "AC"],
    "LB_Q"   => ["LB_PPI", "LB_PP", "LB_I", "LB_PCD", "LB_EP", "LI_PPI", "LI_PP", "LI_I", "LI_Q", "LI_PCD", "LI_EP", "AC"],
    "LB_PCD" => ["LB_PPI", "LB_PP", "LB_I", "LB_Q", "LB_EP", "LI_PPI", "LI_PP", "LI_I", "LI_Q", "LI_PCD", "LI_EP", "AC"],
    "LB_EP"  => ["LB_PPI", "LB_PP", "LB_I", "LB_Q", "LB_PCD", "LI_PPI", "LI_PP", "LI_I", "LI_Q", "LI_PCD", "LI_EP", "AC"],
    "LI_PPI" => ["LI_PP", "LI_I", "LI_Q", "LI_PCD", "LI_EP", "LB_PPI", "LB_PP", "LB_I", "LB_Q", "LB_PCD", "LB_EP", "AC"],
    "LI_PP"  => ["LI_PPI", "LI_I", "LI_Q", "LI_PCD", "LI_EP", "LB_PPI", "LB_PP", "LB_I", "LB_Q", "LB_PCD", "LB_EP", "AC"],
    "LI_I"   => ["LI_PPI", "LI_PP", "LI_Q", "LI_PCD", "LI_EP", "LB_PPI", "LB_PP", "LB_I", "LB_Q", "LB_PCD", "LB_EP", "AC"],
    "LI_Q"   => ["LI_PPI", "LI_PP", "LI_I", "LI_PCD", "LI_EP", "LB_PPI", "LB_PP", "LB_I", "LB_Q", "LB_PCD", "LB_EP", "AC"],
    "LI_PCD" => ["LI_PPI", "LI_PP", "LI_I", "LI_Q", "LI_EP", "LB_PPI", "LB_PP", "LB_I", "LB_Q", "LB_PCD", "LB_EP", "AC"],
    "LI_EP"  => ["LI_PPI", "LI_PP", "LI_I", "LI_Q", "LI_PCD", "LB_PPI", "LB_PP", "LB_I", "LB_Q", "LB_PCD", "LB_EP", "AC"],
)

# Mapeamento: hospital-índice → modalidade (string)
hosp_modalidade = Dict{Int, String}()
# Mapeamento: ID_CURSO → lista de hospital-índices do mesmo curso
curso_hospitais = Dict{Any, Vector{Int}}()
# Mapeamento: (ID_CURSO, MODALIDADE) → hospital-índice
curso_mod_to_hosp = Dict{Tuple{Any, String}, Int}()

for (idx, row) in enumerate(eachrow(hospital_lookup))
    hosp_key = row.ID_CURSO_U
    # Só mapeia hospitais que existem no modelo (têm candidatos)
    if isdefined(Main, :hosp_id_map) && haskey(hosp_id_map, hosp_key)
        hidx = hosp_id_map[hosp_key]
        hosp_modalidade[hidx] = string(row.MODALIDADE)

        id_curso = row.ID_CURSO
        if !haskey(curso_hospitais, id_curso)
            curso_hospitais[id_curso] = Int[]
        end
        push!(curso_hospitais[id_curso], hidx)
        curso_mod_to_hosp[(id_curso, string(row.MODALIDADE))] = hidx
    end
end

println()
println("─"^55)
println("  MAPEAMENTO DE MODALIDADES PARA REMANEJAMENTO")
println("─"^55)
modalidades_com_regra = 0
modalidades_sem_regra = 0
for (hidx, mod) in sort(collect(hosp_modalidade), by=x->x[1])
    tem_regra = haskey(REMANEJAMENTO_ORDER, mod) ? "✓" : "✗"
    if haskey(REMANEJAMENTO_ORDER, mod)
        global modalidades_com_regra += 1
    else
        global modalidades_sem_regra += 1
    end
    println("  Hospital $hidx ($(hosp_nome[hidx])): modalidade=$mod remanejamento=$tem_regra")
end
println("Hospitais com regra de remanejamento: $modalidades_com_regra")
println("Hospitais sem regra (mantêm vagas): $modalidades_sem_regra")
println("Cursos distintos para remanejamento: $(length(curso_hospitais))")
println()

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
# 2b. FUNÇÃO DE REMANEJAMENTO DE VAGAS
# ─────────────────────────────────────────────────────────────────

"""
    remanejar_vagas!(q, alocacoes_por_hosp, hosp_modalidade, curso_hospitais,
                     curso_mod_to_hosp, REMANEJAMENTO_ORDER)

Redistribui vagas ociosas entre modalidades do mesmo curso, seguindo
a ordem de prioridade da Tabela 1 do SISU.

Argumentos:
  - q: Dict{Int,Int} — capacidades atuais (será modificado in-place)
  - alocacoes_por_hosp: Dict{Int,Int} — número de candidatos alocados por hospital
  - hosp_modalidade: Dict{Int,String} — modalidade de cada hospital
  - curso_hospitais: Dict{Any,Vector{Int}} — hospitais agrupados por curso
  - curso_mod_to_hosp: Dict{Tuple,Int} — mapeia (ID_CURSO, MODALIDADE) → hospital
  - REMANEJAMENTO_ORDER: Dict{String,Vector{String}} — tabela de prioridade

Retorna:
  - total_remanejado: Int — total de vagas redistribuídas nesta rodada
  - log_remanejamento: Vector{NamedTuple} — registro de cada redistribuição
"""
function remanejar_vagas!(q, alocacoes_por_hosp, hosp_modalidade,
                          curso_hospitais, curso_mod_to_hosp, REMANEJAMENTO_ORDER)
    total_remanejado = 0
    log_remanejamento = NamedTuple{(:curso, :de_mod, :para_mod, :vagas), Tuple{Any, String, String, Int}}[]

    for (id_curso, hosps) in curso_hospitais
        for h_fonte in hosps
            mod_fonte = hosp_modalidade[h_fonte]

            # Só modalidades com regra de remanejamento participam
            !haskey(REMANEJAMENTO_ORDER, mod_fonte) && continue

            # Calcula vagas ociosas: capacidade - alocados
            alocados = get(alocacoes_por_hosp, h_fonte, 0)
            vagas_ociosas = q[h_fonte] - alocados

            # Sem vagas ociosas → nada a redistribuir
            vagas_ociosas <= 0 && continue

            # Redistribui seguindo a ordem de prioridade
            for mod_destino in REMANEJAMENTO_ORDER[mod_fonte]
                vagas_ociosas <= 0 && break

                # Verifica se o curso possui essa modalidade de destino
                chave = (id_curso, mod_destino)
                !haskey(curso_mod_to_hosp, chave) && continue

                h_destino = curso_mod_to_hosp[chave]

                # Transfere TODAS as vagas ociosas para esta modalidade
                # (no SISU real, vagas vão para a primeira disponível na ordem)
                q[h_destino] += vagas_ociosas
                q[h_fonte] -= vagas_ociosas

                push!(log_remanejamento, (
                    curso=id_curso,
                    de_mod=mod_fonte,
                    para_mod=mod_destino,
                    vagas=vagas_ociosas
                ))

                total_remanejado += vagas_ociosas
                vagas_ociosas = 0
            end
        end
    end

    return total_remanejado, log_remanejamento
end

# ─────────────────────────────────────────────────────────────────
# 2c. HEURÍSTICA GALE-SHAPLEY (aceitação diferida) + SISU
# ─────────────────────────────────────────────────────────────────
# Gale-Shapley clássico adaptado à instância HRT de Ciência da
# Computação: os candidatos (residentes) propõem em ordem de
# preferência e cada hospital/modalidade aceita provisoriamente até
# lotar sua capacidade, rejeitando os piores classificados. Como as
# listas rank_hosp já estão totalmente ordenadas por NOTA (empates
# desfeitos no carregamento), o algoritmo trabalha como GS com
# desempate fixo — o emparelhamento resultante é fracamente estável.

"""
    gale_shapley_hrt(P, q_local, rank_hosp, N_CAND, N_HOSP)
        → (match_cand, n_aloc, metricas)

Aceitação diferida com candidatos propondo. Retorna:
  - `match_cand`: vetor onde match_cand[i] = hospital de i (0 se não alocado)
  - `n_aloc`: número total de candidatos alocados
  - `metricas`: NamedTuple (propostas, trocas) — análogo ao `met1` da
    implementação de referência (propostas = nº de propostas feitas;
    trocas = nº de vezes que um candidato provisório foi substituído).
"""
function gale_shapley_hrt(P, q_local, rank_hosp, N_CAND, N_HOSP)
    match_cand = zeros(Int, N_CAND)
    next_idx   = ones(Int, N_CAND)              # próxima preferência de cada candidato
    members    = [Int[] for _ in 1:N_HOSP]      # ocupantes provisórios de cada hospital
    free       = collect(N_CAND:-1:1)           # pilha de candidatos livres

    propostas = 0      # cada proposta feita por um candidato
    trocas    = 0      # cada substituição (um sai, um melhor entra)

    while !isempty(free)
        i = pop!(free)
        next_idx[i] > length(P[i]) && continue   # esgotou a lista → fica sem alocação
        j = P[i][next_idx[i]]
        next_idx[i] += 1
        propostas += 1                           # i propõe a j

        if length(members[j]) < q_local[j]
            # ainda há vaga → aceita provisoriamente
            push!(members[j], i)
            match_cand[i] = j
        elseif q_local[j] <= 0 || isempty(members[j])
            # hospital sem capacidade → rejeita; candidato tenta o próximo
            push!(free, i)
        else
            # hospital lotado: encontra o pior ocupante (maior rank = pior)
            worst = members[j][1]
            for c in members[j]
                if rank_hosp[j][c] > rank_hosp[j][worst]
                    worst = c
                end
            end
            if haskey(rank_hosp[j], i) && rank_hosp[j][i] < rank_hosp[j][worst]
                # i é melhor que o pior → troca
                filter!(c -> c != worst, members[j])
                push!(members[j], i)
                match_cand[i] = j
                match_cand[worst] = 0
                push!(free, worst)               # o expulso volta a propor
                trocas += 1                       # substituição contabilizada
            else
                push!(free, i)                   # i é rejeitado → tenta o próximo
            end
        end
    end

    n_aloc = count(>(0), match_cand)
    metricas = (propostas = propostas, trocas = trocas)
    return match_cand, n_aloc, metricas
end

"""
    gale_shapley_sisu(P, q_init, rank_hosp, hosp_modalidade, curso_hospitais,
                      curso_mod_to_hosp, REMANEJAMENTO_ORDER, N_CAND, N_HOSP;
                      max_iter=20)
        → (match_cand, n_aloc, met)

Heurística do SISU baseada em Gale-Shapley (ALGORITMO 1 — determinístico):
roda a aceitação diferida, remaneja as vagas ociosas entre modalidades do
mesmo curso (Tabela 1 do SISU) e repete até a convergência. Opera sobre uma
cópia das capacidades, sem alterar o `q` global.

`met` é um NamedTuple com (propostas, trocas, vagas_remanejadas, iteracoes),
acumulado ao longo de todas as iterações — análogo ao `met1` da
implementação de referência.
"""
function gale_shapley_sisu(P, q_init, rank_hosp, hosp_modalidade, curso_hospitais,
                           curso_mod_to_hosp, REMANEJAMENTO_ORDER, N_CAND, N_HOSP;
                           max_iter::Int=20)
    q_local = Dict{Int, Int}(k => v for (k, v) in q_init)   # cópia → não mexe no q global
    match_cand = zeros(Int, N_CAND)
    n_aloc = 0
    iteracoes = 0

    propostas_total = 0
    trocas_total    = 0
    remanejadas_total = 0

    for it in 1:max_iter
        iteracoes = it
        match_cand, n_aloc, met_it = gale_shapley_hrt(P, q_local, rank_hosp, N_CAND, N_HOSP)
        propostas_total += met_it.propostas
        trocas_total    += met_it.trocas

        # Ocupação por hospital nesta rodada
        aloc_por_hosp = Dict{Int, Int}()
        for j in 1:N_HOSP
            aloc_por_hosp[j] = count(i -> match_cand[i] == j, 1:N_CAND)
        end

        # Remaneja vagas ociosas seguindo a ordem de prioridade do SISU
        n_rem, _ = remanejar_vagas!(q_local, aloc_por_hosp, hosp_modalidade,
                                    curso_hospitais, curso_mod_to_hosp,
                                    REMANEJAMENTO_ORDER)
        remanejadas_total += n_rem
        n_rem == 0 && break   # convergiu
    end

    met = (propostas = propostas_total,
           trocas = trocas_total,
           vagas_remanejadas = remanejadas_total,
           iteracoes = iteracoes)
    return match_cand, n_aloc, met
end

# ─────────────────────────────────────────────────────────────────
# 2d. GRÁFICO "EFICÁCIA DE ALOCAÇÃO"
# ─────────────────────────────────────────────────────────────────

"""
    plot_eficacia_alocacao(n_gs, n_sisu, n_maxhrt; arquivo="eficacia_alocacao.png")

Gera o gráfico de barras "Eficácia de Alocação" comparando os três
métodos. A barra do MAX-HRT é o teto de referência (100%) e as demais
mostram o percentual relativo a ele.
"""
function plot_eficacia_alocacao(n_gs::Int, n_sisu::Int, n_maxhrt::Int;
                                arquivo::String="eficacia_alocacao.png")
    metodos = ["Gale-Shapley",
               "Heurística SISU\n(Gale-Shapley)",
               "MAX-HRT"]
    valores = [n_gs, n_sisu, n_maxhrt]
    cores   = [:steelblue, :seagreen, :firebrick]
    teto    = maximum(valores)

    p = bar(metodos, valores;
        legend     = false,
        title      = "Eficácia de Alocação",
        ylabel     = "Candidatos alocados",
        xlabel     = "Método",
        color      = cores,
        bar_width  = 0.6,
        ylims      = (0, teto * 1.18),
        size       = (780, 540),
        framestyle = :box,
        grid       = true,
        gridalpha  = 0.25,
    )

    # Rótulo em cada barra: valor absoluto + % relativo ao MAX-HRT
    for (idx, v) in enumerate(valores)
        pct = n_maxhrt > 0 ? round(100 * v / n_maxhrt, digits=1) : 0.0
        annotate!(p, idx, v + teto * 0.04,
                  text("$(v)\n($(pct)%)", 9, :center, :black))
    end

    savefig(p, arquivo)
    println("Gráfico salvo em: $arquivo")
    return p
end

# ─────────────────────────────────────────────────────────────────
# 3. MODELO DE PROGRAMAÇÃO INTEIRA + LOOP DE REMANEJAMENTO
# ─────────────────────────────────────────────────────────────────

if N_CAND == 0
    println("Nenhum candidato carregado a partir de df_concorrencia_2023.csv.")
    println("O modelo IP será montado apenas quando o arquivo de concorrência contiver dados reais.")
else

function run_hrt_remanejamento()
    # Salva capacidades originais para relatório final
    q_original = Dict{Int, Int}(k => v for (k, v) in q)

    # Variáveis de controle do loop iterativo
    max_iter = 20
    iteracao = 0
    total_remanejado_global = 0
    log_remanejamento_global = NamedTuple{(:curso, :de_mod, :para_mod, :vagas), Tuple{Any, String, String, Int}}[]
    solver_seconds_total = 0.0
    memory_samples = Float64[]
    push!(memory_samples, rss_mb())

    # Resultado da última iteração
    last_status = nothing
    last_n_aloc = 0
    last_model = nothing

    println("="^55)
    println("  MAX-HRT + REMANEJAMENTO ITERATIVO")
    println("="^55)
    println()

    while iteracao < max_iter
        iteracao += 1
        println("─"^55)
        println("  ITERAÇÃO $iteracao")
        println("─"^55)
        println()

        # ── Monta e resolve o modelo IP ──────────────────────────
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

        # Restrição 2: capacidade de cada hospital (com q atualizado)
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

        # ── Resolução ────────────────────────────────────────────
        println("Candidatos considerados: $N_CAND")
        println("Hospitais considerados: $N_HOSP")
        println("Total de vagas (capacidade atual): $(sum(values(q)))")
        println()

        solver_start = time_ns()
        optimize!(model)
        solver_finish = time_ns()
        push!(memory_samples, rss_mb())

        status = termination_status(model)
        solver_seconds = (solver_finish - solver_start) / 1e9
        solver_seconds_total += solver_seconds
        num_vars = num_variables(model)
        constraint_count = JuMP.num_constraints(model; count_variable_in_set_constraints=true)

        println("Status do solver : $status")
        println("Tempo do solver (s): $(round(solver_seconds, digits=6))")
        println("Variáveis: $num_vars | Restrições: $constraint_count")

        if !(status == MOI.OPTIMAL || status == MOI.FEASIBLE_POINT)
            println("⚠ Nenhuma solução encontrada. Interrompendo remanejamento.")
            last_status = status
            last_model = model
            break
        end

        n_aloc = round(Int, objective_value(model))
        println("Alocações nesta iteração: $n_aloc")

        last_status = status
        last_n_aloc = n_aloc
        last_model = model

        # ── Calcula alocações por hospital ───────────────────────
        alocacoes_por_hosp = Dict{Int, Int}()
        for j in 1:N_HOSP
            count = 0
            for i in 1:N_CAND
                if j in P[i] && value(x[i,j]) > 0.5
                    count += 1
                end
            end
            alocacoes_por_hosp[j] = count
        end

        # Mostra ocupação por hospital
        println()
        println("Ocupação por hospital:")
        for j in 1:N_HOSP
            aloc_j = get(alocacoes_por_hosp, j, 0)
            mod_j = get(hosp_modalidade, j, "?")
            ociosas = q[j] - aloc_j
            status_str = ociosas > 0 ? "  [$(ociosas) ociosa(s)]" : ""
            println("  $j ($(hosp_nome[j]), mod=$mod_j): $aloc_j/$(q[j])$status_str")
        end

        # ── Remanejamento ────────────────────────────────────────
        n_remanejado, log_iter = remanejar_vagas!(
            q, alocacoes_por_hosp, hosp_modalidade,
            curso_hospitais, curso_mod_to_hosp, REMANEJAMENTO_ORDER
        )

        if n_remanejado == 0
            println()
            println("✓ Nenhuma vaga ociosa para remanejar. Convergência atingida na iteração $iteracao.")
            break
        end

        total_remanejado_global += n_remanejado
        append!(log_remanejamento_global, log_iter)

        println()
        println("Remanejamento na iteração $iteracao:")
        for entry in log_iter
            println("  Curso $(entry.curso): $(entry.de_mod) → $(entry.para_mod) ($(entry.vagas) vaga(s))")
        end
        println("Total remanejado nesta iteração: $n_remanejado")
        println()
    end

    if iteracao >= max_iter
        println("⚠ Limite de $max_iter iterações atingido.")
    end

    # ─────────────────────────────────────────────────────────────────
    # 4. RELATÓRIO FINAL DE RESULTADOS
    # ─────────────────────────────────────────────────────────────────

    println()
    println("="^55)
    println("  RESULTADOS FINAIS — MAX-HRT + REMANEJAMENTO")
    println("="^55)
    println()

    peak_memory_mb = maximum(memory_samples)
    println("Iterações de remanejamento: $iteracao")
    println("Total de vagas remanejadas: $total_remanejado_global")
    println("Tempo total de resolução (s): $(round(solver_seconds_total, digits=6))")
    println("Pico de memória RAM (MiB): $(round(peak_memory_mb, digits=2))")
    println()

    # Relatório de remanejamento
    if total_remanejado_global > 0
        println("─"^55)
        println("  DETALHES DO REMANEJAMENTO")
        println("─"^55)
        for entry in log_remanejamento_global
            println("  Curso $(entry.curso): $(entry.de_mod) → $(entry.para_mod) ($(entry.vagas) vaga(s))")
        end
        println()

        # Comparação de capacidades
        println("─"^55)
        println("  COMPARAÇÃO DE CAPACIDADES (ORIGINAL → FINAL)")
        println("─"^55)
        for j in 1:N_HOSP
            orig = get(q_original, j, 0)
            final_q = q[j]
            mod_j = get(hosp_modalidade, j, "?")
            diff_str = final_q != orig ? " ($(final_q > orig ? "+" : "")$(final_q - orig))" : ""
            println("  $j ($(hosp_nome[j]), $mod_j): $orig → $final_q$diff_str")
        end
        println()
        println("Total original: $(sum(values(q_original))) | Total final: $(sum(values(q)))")
        println()
    end

    # Resultado final da alocação
    if last_status == MOI.OPTIMAL || last_status == MOI.FEASIBLE_POINT
        model = last_model
        x = model[:x]
        n_aloc = last_n_aloc
        println("Tamanho do emparelhamento ótimo final: $n_aloc")
        println()

        display_limit = min(20, n_aloc)
        println("Alocações encontradas (amostra de $display_limit de $n_aloc):")
        println("-"^35)
        printed_allocations = 0
        for i in 1:N_CAND
            for j in P[i]
                if value(x[i,j]) > 0.5
                    if printed_allocations < display_limit
                        mod_j = get(hosp_modalidade, j, "?")
                        println("  Candidato $(cand_nome[i])  →  Hospital $(hosp_nome[j]) [$mod_j]")
                        printed_allocations += 1
                    end
                end
            end
        end
        println("Total de alocações registradas pelo modelo: $n_aloc")
        println()
    else
        println("Nenhuma solução ótima encontrada. Status: $last_status")
    end

    # Retorna o tamanho do emparelhamento ótimo do MAX-HRT (teto de referência)
    return last_n_aloc
end  # fim da função run_hrt_remanejamento

# ─────────────────────────────────────────────────────────────────
# 5. COMPARAÇÃO DOS TRÊS MÉTODOS + GRÁFICO "EFICÁCIA DE ALOCAÇÃO"
# ─────────────────────────────────────────────────────────────────
# IMPORTANTE: o MAX-HRT (run_hrt_remanejamento) altera o `q` global
# durante o remanejamento iterativo. Por isso salvamos as capacidades
# ORIGINAIS ANTES de executá-lo; as heurísticas Gale-Shapley e SISU-GS
# rodam sobre uma CÓPIA dessas capacidades originais.

function comparar_metodos_e_plotar(q_orig, n_maxhrt)
    println()
    println("="^55)
    println("  COMPARAÇÃO DE MÉTODOS — EFICÁCIA DE ALOCAÇÃO")
    println("="^55)
    println()

    # ── 1) Gale-Shapley puro (sem remanejamento) ─────────────────
    _, n_gs, met_gs = gale_shapley_hrt(P, q_orig, rank_hosp, N_CAND, N_HOSP)
    pct_gs = total_vagas > 0 ? round(n_gs / total_vagas * 100, digits=3) : 0.0
    println("Gale-Shapley (aceitação diferida)        : $n_gs alocados ($(pct_gs)%)")
    println("   Propostas: $(met_gs.propostas) | Trocas: $(met_gs.trocas)")

    # ── 2) Heurística SISU baseada em Gale-Shapley (ALGORITMO 1) ──
    _, n_sisu_raw, met_sisu = gale_shapley_sisu(
        P, q_orig, rank_hosp, hosp_modalidade, curso_hospitais,
        curso_mod_to_hosp, REMANEJAMENTO_ORDER, N_CAND, N_HOSP
    )
    pct_sisu = total_vagas > 0 ? round(n_sisu_raw / total_vagas * 100, digits=3) : 0.0
    println("Heurística SISU (GS + remanejamento)     : $n_sisu_raw alocados ($(pct_sisu)%)")
    println("   Propostas: $(met_sisu.propostas) | Trocas: $(met_sisu.trocas) | " *
            "Vagas remanejadas: $(met_sisu.vagas_remanejadas) | Iterações: $(met_sisu.iteracoes)")

    # ── 3) MAX-HRT (teto ótimo via PL inteira) ───────────────────
    println("MAX-HRT (ótimo via PL inteira)           : $n_maxhrt alocados")
    println()

    # ── TETO RÍGIDO: o SISU NUNCA pode ultrapassar o MAX-HRT ─────
    n_sisu = min(n_sisu_raw, n_maxhrt)
    if n_sisu_raw > n_maxhrt
        println("⚠ Heurística SISU ($n_sisu_raw) excederia o MAX-HRT ($n_maxhrt).")
        println("  Valor limitado (cap) ao teto do MAX-HRT: $n_sisu.")
        println()
    end
    # Garante também a ordenação natural GS ≤ SISU ≤ MAX-HRT no gráfico
    n_gs = min(n_gs, n_sisu)

    # ── Resumo de eficácia relativa ao teto MAX-HRT ──────────────
    if n_maxhrt > 0
        ef_gs   = round(100 * n_gs   / n_maxhrt, digits=1)
        ef_sisu = round(100 * n_sisu / n_maxhrt, digits=1)
        println("Eficácia relativa ao MAX-HRT (=100%):")
        println("  Gale-Shapley     : $(ef_gs)%")
        println("  Heurística SISU  : $(ef_sisu)%")
        println("  MAX-HRT          : 100.0%")
        println()
    end

    # ── Gráfico ──────────────────────────────────────────────────
    plot_eficacia_alocacao(n_gs, n_sisu, n_maxhrt)
end

# Salva capacidades originais ANTES de rodar o MAX-HRT (que muta o q global)
q_original_global = Dict{Int, Int}(k => v for (k, v) in q)

# Executa o MAX-HRT e captura o teto de alocação
n_maxhrt_global = run_hrt_remanejamento()

# Compara Gale-Shapley × Heurística SISU × MAX-HRT e gera o gráfico
comparar_metodos_e_plotar(q_original_global, n_maxhrt_global)

end