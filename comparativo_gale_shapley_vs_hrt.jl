"""
Script de comparação entre o Gale-Shapley (SISU 2023) e o Modelo Max-HRT com Remanejamento
Compara e plota apenas a quantidade de vagas alocadas (candidatos aprovados).
"""

using CSV
using DataFrames
using JuMP
using Gurobi
using Statistics
using Plots

# ─────────────────────────────────────────────────────────────────
# 1. DADOS DE ENTRADA A PARTIR DOS CSVs (Idêntico ao hrt_model.jl)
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

println("Carregando dataframes...")
vagas = load_dataframe(VAGAS_FILE)
concorrencia = load_dataframe(CONCORRENCIA_FILE)

println("Linhas em $VAGAS_FILE: $(nrow(vagas))")
println("Linhas em $CONCORRENCIA_FILE: $(nrow(concorrencia))")

if nrow(vagas) == 0
    error("Nenhuma linha de vagas disponível in $VAGAS_FILE")
end

# Filtra o estudo de caso real para o curso exato de Ciência da Computação
vagas = filter(row -> !ismissing(row.MODALIDADE) && !ismissing(row.QT_VAGAS_CONCORRENCIA) && is_exact_ciencia_da_computacao_course(row.NO_CURSO), vagas)
vagas[!, :capacity] = Int.(round.(coalesce.(vagas[!, :QT_VAGAS_CONCORRENCIA], 0)))

hospital_lookup = unique(vagas[:, [:ID_CURSO, :MODALIDADE, :ID_CURSO_U, :NO_CURSO, :capacity]], keep=:first)
sort!(hospital_lookup, [:ID_CURSO, :MODALIDADE])

hosp_nome = Dict{Int, String}()
q = Dict{Int, Int}()
for (idx, row) in enumerate(eachrow(hospital_lookup))
    hosp_nome[idx] = string(row.ID_CURSO_U)
    q[idx] = row.capacity
end

N_HOSP = nrow(hospital_lookup)

# Mapeia o CSV de concorrência para os hospitais reais
concorrencia = leftjoin(concorrencia, hospital_lookup[:, [:ID_CURSO, :MODALIDADE, :ID_CURSO_U]],
    on = [:ID_CURSO => :ID_CURSO, :MODALIDADE_INSCRICAO => :MODALIDADE])
concorrencia = filter(row -> !ismissing(row.ID_CURSO_U), concorrencia)

# ─────────────────────────────────────────────────────────────────
# 1.5 CÁLCULO DAS VAGAS ALOCADAS NO GALE SHAPLEY DO SISU REAL
# ─────────────────────────────────────────────────────────────────
# No SISU real (que roda Gale-Shapley), as alocações finais estão marcadas com APROVADO == "S"
approved_sisu = filter(row -> row.APROVADO == "S", concorrencia)
total_alocacoes_sisu = length(unique(approved_sisu.ID_CANDIDATO))
println("Gale-Shapley (SISU) - Candidatos aprovados: $total_alocacoes_sisu")

# ─────────────────────────────────────────────────────────────────
# Configurações de preferência do Max-HRT
# ─────────────────────────────────────────────────────────────────
tie_count = 0
total_vagas = 0

if nrow(concorrencia) == 0
    error("Nenhum par candidato-hospital válido em df_concorrencia_2023.csv")
end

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

# ─────────────────────────────────────────────────────────────────
# 2. TABELA DE REMANEJAMENTO (SISU — Tabela 1)
# ─────────────────────────────────────────────────────────────────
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

hosp_modalidade = Dict{Int, String}()
curso_hospitais = Dict{Any, Vector{Int}}()
curso_mod_to_hosp = Dict{Tuple{Any, String}, Int}()

for (idx, row) in enumerate(eachrow(hospital_lookup))
    hosp_key = row.ID_CURSO_U
    if haskey(hosp_id_map, hosp_key)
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

# ─────────────────────────────────────────────────────────────────
# 3. FUNÇÕES AUXILIARES: Si,j e Ti,j
# ─────────────────────────────────────────────────────────────────
function compute_S(i::Int, j::Int)::Vector{Int}
    [h for h in P[i] if rank_cand[i][h] <= rank_cand[i][j]]
end

function compute_T(i::Int, j::Int)::Vector{Int}
    [r for r in 1:N_CAND
        if j in P[r] && haskey(rank_hosp[j], r) && rank_hosp[j][r] <= rank_hosp[j][i]]
end

# ─────────────────────────────────────────────────────────────────
# 4. FUNÇÃO DE REMANEJAMENTO DE VAGAS
# ─────────────────────────────────────────────────────────────────
function remanejar_vagas!(q, alocacoes_por_hosp, hosp_modalidade,
                          curso_hospitais, curso_mod_to_hosp, REMANEJAMENTO_ORDER)
    total_remanejado = 0
    for (id_curso, hosps) in curso_hospitais
        for h_fonte in hosps
            mod_fonte = hosp_modalidade[h_fonte]
            !haskey(REMANEJAMENTO_ORDER, mod_fonte) && continue

            alocados = get(alocacoes_por_hosp, h_fonte, 0)
            vagas_ociosas = q[h_fonte] - alocados
            vagas_ociosas <= 0 && continue

            for mod_destino in REMANEJAMENTO_ORDER[mod_fonte]
                vagas_ociosas <= 0 && break
                chave = (id_curso, mod_destino)
                !haskey(curso_mod_to_hosp, chave) && continue

                h_destino = curso_mod_to_hosp[chave]
                q[h_destino] += vagas_ociosas
                q[h_fonte] -= vagas_ociosas
                total_remanejado += vagas_ociosas
                vagas_ociosas = 0
            end
        end
    end
    return total_remanejado
end

# ─────────────────────────────────────────────────────────────────
# 5. EXECUÇÃO DO MODELO MAX-HRT COM REMANEJAMENTO (IP LOOP)
# ─────────────────────────────────────────────────────────────────
function run_hrt_remanejamento()
    max_iter = 20
    iteracao = 0
    last_n_aloc = 0

    println("Iniciando resolucao iterativa do Max-HRT...")
    while iteracao < max_iter
        iteracao += 1
        println("Iteracao Max-HRT: $iteracao")
        
        model = Model(Gurobi.Optimizer)
        set_silent(model)

        @variable(model, x[i in 1:N_CAND, j in P[i]], Bin)
        @objective(model, Max, sum(x[i,j] for i in 1:N_CAND for j in P[i]))

        for i in 1:N_CAND
            @constraint(model, sum(x[i,j] for j in P[i]) <= 1)
        end

        for j in 1:N_HOSP
            cands_j = [i for i in 1:N_CAND if j in P[i]]
            isempty(cands_j) && continue
            @constraint(model, sum(x[i,j] for i in cands_j) <= q[j])
        end

        for i in 1:N_CAND
            for j in P[i]
                Sij = compute_S(i, j)
                Tij = compute_T(i, j)
                expr_S = isempty(Sij) ? 0.0 : sum(x[i,h] for h in Sij)
                expr_T = isempty(Tij) ? 0.0 : sum(x[r,j] for r in Tij)
                @constraint(model, q[j] * (1 - expr_S) - expr_T <= 0)
            end
        end

        optimize!(model)
        status = termination_status(model)

        if !(status == MOI.OPTIMAL || status == MOI.FEASIBLE_POINT)
            println("Erro na otimizacao. Interrompendo.")
            break
        end

        n_aloc = round(Int, objective_value(model))
        println("Alocados nesta iteracao: $n_aloc")
        last_n_aloc = n_aloc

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

        n_remanejado = remanejar_vagas!(
            q, alocacoes_por_hosp, hosp_modalidade,
            curso_hospitais, curso_mod_to_hosp, REMANEJAMENTO_ORDER
        )

        if n_remanejado == 0
            println("Convergencia atingida na iteracao $iteracao.")
            break
        end
        println("Vagas remanejadas: $n_remanejado")
    end
    return last_n_aloc
end

total_alocacoes_hrt = run_hrt_remanejamento()

# ─────────────────────────────────────────────────────────────────
# 6. IMPRESSÃO DO COMPARATIVO E GERAÇÃO DE GRÁFICO
# ─────────────────────────────────────────────────────────────────
println("\n" * "="^55)
println("              RESULTADO DO COMPARATIVO")
println("="^55)
println("Gale-Shapley (SISU Real):  $total_alocacoes_sisu vagas alocadas")
println("Max-HRT com Remanejamento: $total_alocacoes_hrt vagas alocadas")
println("Total de Vagas Ofertadas:  $total_vagas")
println("Diferença absoluta:        $(total_alocacoes_hrt - total_alocacoes_sisu) vagas")
println("Diferença percentual:      $(round((total_alocacoes_hrt - total_alocacoes_sisu)/total_alocacoes_sisu * 100, digits=2))%")
println("="^55)

# Plotando o gráfico comparativo
x_labels = ["Gale-Shapley (SISU)", "Max-HRT com Remanejamento"]
y_values = [total_alocacoes_sisu, total_alocacoes_hrt]

p = bar(x_labels, y_values,
    title = "Comparação de Vagas Alocadas (Ciência da Computação)",
    ylabel = "Vagas Alocadas / Candidatos Aprovados",
    legend = false,
    color = [:blue, :orange],
    ylim = (0, total_vagas * 1.1),
    bar_width = 0.5,
    linewidth = 1,
    linecolor = :black,
    titlefontsize = 12,
    guidefontsize = 10,
    tickfontsize = 9
)

# Adiciona anotações de texto no topo das barras
for (i, val) in enumerate(y_values)
    annotate!(i, val + (total_vagas * 0.02), text(string(val), :center, :bottom, 10, :black, :bold))
end

# Adiciona linha tracejada com o total de vagas ofertadas
hline!([total_vagas], line=(:red, :dash, 2), label="Total de Vagas Ofertadas ($total_vagas)")

# Mostra legenda para a linha de vagas
plot!(p, legend=:bottomright, label=["" "" "Total de Vagas Ofertadas ($total_vagas)"])

savefig("comparativo_vagas.png")
println("Gráfico salvo com sucesso como 'comparativo_vagas.png'.")
