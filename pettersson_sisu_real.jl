"""
╔═════════════════════════════════════════════════════════════════════════╗
║  HEURÍSTICA DE PETTERSSON (2024) — INSTÂNCIA REAL SISU 2023            ║
║  Ciência da Computação — mesma instância do hrt_model.jl               ║
╚═════════════════════════════════════════════════════════════════════════╝

Lê os CSVs reais (df_vagas_2023.csv e df_concorrencia_2023.csv) e constrói
a mesma instância usada pelo MAX-HRT, mas aplica a heurística de Pettersson
(Remover-Cauda) como pré-processamento para truncar listas de preferência
dos hospitais.

Pré-requisitos:
    julia> import Pkg
    julia> Pkg.add(["JuMP", "HiGHS", "CSV", "DataFrames"])

Uso:
    julia pettersson_sisu_real.jl
"""

using CSV
using DataFrames
using JuMP
using HiGHS
using Statistics

# ═══════════════════════════════════════════════════════════════════════════════
# 1. CARREGAMENTO DOS DADOS (IDÊNTICO AO hrt_model.jl)
# ═══════════════════════════════════════════════════════════════════════════════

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

println("╔" * "═"^73 * "╗")
println("║" * " "^8 * "PETTERSSON (2024) — INSTÂNCIA REAL SISU 2023" * " "^20 * "║")
println("║" * " "^8 * "Curso: Ciência da Computação" * " "^37 * "║")
println("╚" * "═"^73 * "╝")
println()

vagas = load_dataframe(VAGAS_FILE)
concorrencia = load_dataframe(CONCORRENCIA_FILE)

println("Linhas em $VAGAS_FILE: $(nrow(vagas))")
println("Linhas em $CONCORRENCIA_FILE: $(nrow(concorrencia))")

if nrow(vagas) == 0
    error("Nenhuma linha de vagas disponível em $VAGAS_FILE")
end

# Filtra o curso exato de Ciência da Computação
vagas = filter(row -> !ismissing(row.MODALIDADE) && !ismissing(row.QT_VAGAS_CONCORRENCIA) && is_exact_ciencia_da_computacao_course(row.NO_CURSO), vagas)
vagas[!, :capacity] = Int.(round.(coalesce.(vagas[!, :QT_VAGAS_CONCORRENCIA], 0)))

# Hospital = curso + modalidade
hospital_lookup = unique(vagas[:, [:ID_CURSO, :MODALIDADE, :ID_CURSO_U, :NO_CURSO, :capacity]], keep=:first)
sort!(hospital_lookup, [:ID_CURSO, :MODALIDADE])

# Mapeia concorrência para hospitais reais
concorrencia = leftjoin(concorrencia, hospital_lookup[:, [:ID_CURSO, :MODALIDADE, :ID_CURSO_U]],
    on = [:ID_CURSO => :ID_CURSO, :MODALIDADE_INSCRICAO => :MODALIDADE])
concorrencia = filter(row -> !ismissing(row.ID_CURSO_U), concorrencia)

if nrow(concorrencia) == 0
    error("Nenhum par candidato-hospital válido encontrado para Ciência da Computação.")
end

# ═══════════════════════════════════════════════════════════════════════════════
# 2. CONSTRUÇÃO DA INSTÂNCIA PARA PETTERSSON
# ═══════════════════════════════════════════════════════════════════════════════
# A heurística de Pettersson usa strings como IDs.
# hospital_lists[h] = lista ordenada de candidatos (por nota, desc)
# candidate_lists[c] = lista ordenada de hospitais (por classificação, asc)
# quotas[h] = capacidade do hospital

function build_pettersson_instance()
    # Agrega: para cada par (candidato, hospital), pega a melhor nota e
    # a melhor classificação
    candidate_options = combine(groupby(concorrencia, [:ID_CANDIDATO, :ID_CURSO_U]),
        :CLASSIFICACAO_CM => minimum => :CLASSIFICACAO_CM,
        :NOTA_CANDIDATO => maximum => :NOTA_CANDIDATO,
        :NOTA_R => maximum => :NOTA_R,
        :NOTA_L => maximum => :NOTA_L,
        :NOTA_M => maximum => :NOTA_M,
        :NOTA_CN => maximum => :NOTA_CN,
        :NOTA_CH => maximum => :NOTA_CH)

    # Identifica hospitais e candidatos únicos
    hospital_keys = sort(unique(candidate_options[!, :ID_CURSO_U]))
    cand_keys = sort(unique(candidate_options[!, :ID_CANDIDATO]))

    println("\nInstância construída:")
    println("  Hospitais (cursos × modalidades): $(length(hospital_keys))")
    println("  Candidatos: $(length(cand_keys))")

    # Quotas dos hospitais
    quotas = Dict{String, Int}()
    for row in eachrow(hospital_lookup)
        hkey = string(row.ID_CURSO_U)
        if hkey in string.(hospital_keys)
            quotas[hkey] = row.capacity
        end
    end

    total_vagas = sum(values(quotas))
    println("  Total de vagas: $total_vagas")

    # hospital_lists: para cada hospital, lista de candidatos ordenada por nota (desc)
    hospital_lists = Dict{String, Vector{String}}()
    for hkey in hospital_keys
        hkey_str = string(hkey)
        hosp_rows = filter(row -> row.ID_CURSO_U == hkey, candidate_options)
        sort!(hosp_rows, [:NOTA_CANDIDATO, :NOTA_R, :NOTA_L, :NOTA_M, :NOTA_CN, :NOTA_CH], rev=true)
        hospital_lists[hkey_str] = [string(row.ID_CANDIDATO) for row in eachrow(hosp_rows)]
    end

    # candidate_lists: para cada candidato, lista de hospitais ordenada por classificação (asc)
    candidate_lists = Dict{String, Vector{String}}()
    for cand in cand_keys
        cand_str = string(cand)
        cand_rows = filter(row -> row.ID_CANDIDATO == cand, candidate_options)
        sort!(cand_rows, :CLASSIFICACAO_CM)
        candidate_lists[cand_str] = [string(row.ID_CURSO_U) for row in eachrow(cand_rows)]
    end

    # ----- CÁLCULO E PRINT DA TABELA DE MÉTRICAS -----
    candidatos_analisados = length(cand_keys)
    pares_hospital = length(hospital_keys)
    
    empates_brutos_nota = nrow(candidate_options) - nrow(unique(candidate_options, [:ID_CURSO_U, :NOTA_CANDIDATO]))
    empates_brutos_desempate = nrow(candidate_options) - nrow(unique(candidate_options, [:ID_CURSO_U, :NOTA_CANDIDATO, :NOTA_R, :NOTA_L, :NOTA_M, :NOTA_CN, :NOTA_CH]))
    empates_restantes = nrow(candidate_options) - nrow(unique(candidate_options, [:ID_CURSO_U, :CLASSIFICACAO_CM]))
    empates_candidatos = nrow(candidate_options) - nrow(unique(candidate_options, [:ID_CANDIDATO, :CLASSIFICACAO_CM]))

    println("\n" * "="^75)
    println("  Tabela 2: Caracterização da Instância (Ciência da Computação - SISU 2023)")
    println("="^75)
    println(rpad("Métrica", 70) * " | Valor")
    println("-"^75)
    println(rpad("Candidatos analisados", 70) * " | $candidatos_analisados")
    println(rpad("Pares curso-modalidade (Hospitais)", 70) * " | $pares_hospital")
    println(rpad("Total de vagas ofertadas", 70) * " | $total_vagas")
    println(rpad("Empates brutos nas notas do Enem (antes do desempate MEC)", 70) * " | $empates_brutos_nota")
    println(rpad("Empates brutos nas notas do Enem (após desempate MEC)", 70) * " | $empates_brutos_desempate")
    println(rpad("Empates restantes nas listas dos hospitais (após desempate)", 70) * " | $empates_restantes")
    println(rpad("Empates nas listas dos candidatos (por indiferença de modalidade)", 70) * " | $empates_candidatos")
    println("="^75 * "\n")
    # -------------------------------------------------

    hospitals = [string(h) for h in hospital_keys]
    candidates = [string(c) for c in cand_keys]

    return candidates, hospitals, hospital_lists, candidate_lists, quotas
end

candidates, hospitals, hospital_lists, candidate_lists, quotas = build_pettersson_instance()

# ═══════════════════════════════════════════════════════════════════════════════
# 3. ESTRUTURA DE DADOS DA HEURÍSTICA DE PETTERSSON
# ═══════════════════════════════════════════════════════════════════════════════

struct HospitalPreferences
    candidates::Vector{String}
    hospitals::Vector{String}
    hospital_lists::Dict{String, Vector{String}}
    candidate_lists::Dict{String, Vector{String}}
    quotas::Dict{String, Int}
end

# ═══════════════════════════════════════════════════════════════════════════════
# 4. REDE DE FLUXO E FLUXO MÁXIMO
# ═══════════════════════════════════════════════════════════════════════════════

function build_flow_network(prefs::HospitalPreferences, h::String, t::Int)
    """Constrói a rede de fluxo bipartida N(h,t) para Remover-Cauda(h)."""

    C = prefs.hospital_lists[h][1:t]
    H_prime = Set{String}()
    rank_h_in_candidate = Dict{String, Int}()

    for c in C
        if !haskey(prefs.candidate_lists, c)
            rank_h_in_candidate[c] = 1
            continue
        end
        cand_list = prefs.candidate_lists[c]
        h_rank = findfirst(x -> x == h, cand_list)
        h_rank === nothing && (h_rank = length(cand_list) + 1)
        rank_h_in_candidate[c] = h_rank

        for (idx, h_prime) in enumerate(cand_list)
            if h_prime != h && idx >= h_rank
                push!(H_prime, h_prime)
            end
        end
    end

    H_prime = collect(H_prime)

    # Mapeamento de nós
    node_map = Dict("source" => 1)
    for (i, c) in enumerate(C)
        node_map[c] = 1 + i
    end
    for (i, h_prime) in enumerate(H_prime)
        node_map[h_prime] = 1 + t + i
    end

    source = 1
    sink = 1 + t + length(H_prime) + 1
    node_map["sink"] = sink

    # Construir grafo com capacidades
    graph = Dict{Int, Dict{Int, Int}}()
    for i in 1:sink
        graph[i] = Dict{Int, Int}()
    end

    # Arestas: s → c ∈ C (cap = 1)
    for c in C
        graph[source][node_map[c]] = 1
    end

    # Arestas: c → h' ∈ H' (cap = 1, se preferência)
    for c in C
        if !haskey(prefs.candidate_lists, c)
            continue
        end
        u = node_map[c]
        cand_list = prefs.candidate_lists[c]
        h_rank = rank_h_in_candidate[c]

        for h_prime in H_prime
            h_prime_rank = findfirst(x -> x == h_prime, cand_list)
            if h_prime_rank !== nothing && h_prime_rank >= h_rank
                graph[u][node_map[h_prime]] = 1
            end
        end
    end

    # Arestas: h' → sink (cap = q_h')
    for h_prime in H_prime
        if haskey(prefs.quotas, h_prime)
            graph[node_map[h_prime]][sink] = prefs.quotas[h_prime]
        end
    end

    return graph, node_map, source, sink, C, H_prime
end

function compute_max_flow(graph::Dict, source::Int, sink::Int, n_nodes::Int)
    """Calcula fluxo máximo usando JuMP + HiGHS."""

    model = Model(HiGHS.Optimizer)
    set_silent(model)

    # Extrair arestas
    edges = Tuple{Int, Int}[]
    capacities = Dict{Tuple{Int, Int}, Int}()

    for u in keys(graph)
        for v in keys(graph[u])
            push!(edges, (u, v))
            capacities[(u, v)] = graph[u][v]
        end
    end

    if isempty(edges)
        return 0.0
    end

    @variable(model, f[e in edges] >= 0)

    for (u, v) in edges
        @constraint(model, f[(u, v)] <= capacities[(u, v)])
    end

    for node in 1:n_nodes
        if node != source && node != sink
            inflow = sum(f[(u, node)] for (u, v) in edges if v == node && (u, node) in edges; init=0)
            outflow = sum(f[(node, v)] for (u, v) in edges if u == node && (node, v) in edges; init=0)
            @constraint(model, inflow == outflow)
        end
    end

    obj = sum(f[(source, v)] for (u, v) in edges if u == source && (source, v) in edges; init=0)
    @objective(model, Max, obj)

    optimize!(model)

    if termination_status(model) == MOI.OPTIMAL
        return objective_value(model)
    else
        return 0.0
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PROCEDIMENTO REMOVER-CAUDA(h)
# ═══════════════════════════════════════════════════════════════════════════════

function remover_cauda!(prefs::HospitalPreferences, h::String; verbose::Bool=false)
    """Implementa Remover-Cauda(h) da Heurística de Pettersson."""

    q_h = prefs.quotas[h]
    original_list = prefs.hospital_lists[h]
    m = length(original_list)

    if m <= q_h
        # Lista já é menor ou igual à quota — nada a remover
        return m, 0
    end

    for t in q_h:m
        graph, node_map, source, sink, C, H_prime = build_flow_network(prefs, h, t)
        F = compute_max_flow(graph, source, sink, sink)
        threshold = t - q_h

        if verbose
            println("    t=$t: F=$F, limite=$threshold")
        end

        if F <= threshold
            removed = original_list[t+1:end]
            n_removed = length(removed)

            # Truncar lista do hospital
            prefs.hospital_lists[h] = original_list[1:t]

            # Remover h das listas dos candidatos removidos
            for c in removed
                if haskey(prefs.candidate_lists, c)
                    filter!(x -> x != h, prefs.candidate_lists[c])
                end
            end

            return length(prefs.hospital_lists[h]), n_removed
        end
    end

    return m, 0
end

# ═══════════════════════════════════════════════════════════════════════════════
# 6. EXECUÇÃO DA HEURÍSTICA SOBRE A INSTÂNCIA REAL
# ═══════════════════════════════════════════════════════════════════════════════

function run_pettersson_real()
    prefs = HospitalPreferences(candidates, hospitals, hospital_lists, candidate_lists, quotas)

    # Estado inicial
    println()
    println("=" * "="^74)
    println("  ESTADO INICIAL")
    println("=" * "="^74)
    println()

    total_cands_initial = 0
    for h in hospitals
        n = length(prefs.hospital_lists[h])
        total_cands_initial += n
        q = prefs.quotas[h]
        println("  L($h): $(n) candidatos (quota=$q)")
    end
    println()
    println("  Total de pares (candidato, hospital): $total_cands_initial")

    # Executar Remover-Cauda para cada hospital
    println()
    println("=" * "="^74)
    println("  EXECUTANDO HEURÍSTICA DE PETTERSSON")
    println("=" * "="^74)
    println()

    total_removed = 0
    hospitals_with_cut = 0
    cut_details = Tuple{String, Int, Int, Int}[]  # (hospital, original, new, removed)

    start_time = time_ns()

    for (idx, h) in enumerate(hospitals)
        original_len = length(prefs.hospital_lists[h])
        new_len, n_removed = remover_cauda!(prefs, h)

        if n_removed > 0
            hospitals_with_cut += 1
            total_removed += n_removed
            push!(cut_details, (h, original_len, new_len, n_removed))
            println("  [$idx/$(length(hospitals))] $h: $original_len → $new_len (removidos: $n_removed) ✓ CORTE")
        else
            println("  [$idx/$(length(hospitals))] $h: $original_len → sem corte")
        end
    end

    elapsed = (time_ns() - start_time) / 1e9

    # Estado final
    println()
    println("=" * "="^74)
    println("  RESULTADOS DA HEURÍSTICA DE PETTERSSON")
    println("=" * "="^74)
    println()

    total_cands_final = 0
    for h in hospitals
        n = length(prefs.hospital_lists[h])
        total_cands_final += n
    end

    println("  Hospitais processados: $(length(hospitals))")
    println("  Hospitais com corte: $hospitals_with_cut")
    println("  Total de candidatos removidos: $total_removed")
    println("  Pares iniciais: $total_cands_initial")
    println("  Pares finais: $total_cands_final")
    println("  Redução: $(total_cands_initial - total_cands_final) pares ($(round((total_cands_initial - total_cands_final) / total_cands_initial * 100, digits=2))%)")
    println("  Tempo de execução: $(round(elapsed, digits=4))s")
    println()

    if !isempty(cut_details)
        println("─"^75)
        println("  DETALHES DOS CORTES")
        println("─"^75)
        for (h, orig, new_len, removed) in cut_details
            # Encontra a modalidade do hospital
            mod = ""
            for row in eachrow(hospital_lookup)
                if string(row.ID_CURSO_U) == h
                    mod = string(row.MODALIDADE)
                    break
                end
            end
            println("  $h ($mod): $orig → $new_len (-$removed candidatos)")
        end
        println()
    end

    # Estado final das listas
    println("─"^75)
    println("  LISTAS FINAIS (APÓS PETTERSSON)")
    println("─"^75)
    for h in hospitals
        n = length(prefs.hospital_lists[h])
        q = prefs.quotas[h]
        mod = ""
        for row in eachrow(hospital_lookup)
            if string(row.ID_CURSO_U) == h
                mod = string(row.MODALIDADE)
                break
            end
        end
        ratio = n > 0 ? round(n / q, digits=1) : 0.0
        println("  $h ($mod): $(n) candidatos, quota=$q, ratio=$(ratio)x")
    end

    println()
    println("=" * "="^74)
    println("  ✓ Heurística de Pettersson concluída com sucesso!")
    println("=" * "="^74)
    println()

    return prefs, total_removed
end

# Ponto de entrada
run_pettersson_real()
