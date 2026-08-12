import pandas as pd
import numpy as np
import random
from collections import deque
import heapq
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K_RODADAS = 60
CAMINHO_VAGAS = 'df_vagas_2023.csv'
CAMINHO_CONCORRENCIA = 'df_concorrencia_2023.csv'
VERBOSE = False
N_ITER_VERBOSE = 30

REMANEJAMENTO = {
    'LB_PPI':     ['LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],
    'LB_I':       ['LB_I','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],
    'LI_PPI':     ['LI_PPI','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_Q','LI_PCD','LI_EP','AC'],
    'LI_Q':       ['LI_Q','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_PCD','LI_EP','AC'],
    'LI_PCD':     ['LI_PCD','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_Q','LI_EP','AC'],
    'LI_EP':      ['LI_EP','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_Q','LI_PCD','AC'],
    'LI_PP':      ['LI_PP','LB_PPI','LB_PP','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],
    'LI_PCD_PPI': ['LI_PCD_PPI','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],
    'LI_PCD_PP':  ['LI_PCD_PP','LB_PP','LB_PCD','LB_EP','LI_PP','LI_PCD','LI_EP','AC'],
    'LB_Q':       ['LB_Q','LB_PPI','LB_PCD','LB_EP','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],
    'LB_PCD':     ['LB_PCD','LB_PPI','LB_Q','LB_EP','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],
    'LB_EP':      ['LB_EP','LB_PPI','LB_Q','LB_PCD','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],
    'LB_PP':      ['LB_PP','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_PP','LI_Q','LI_PCD','LI_EP','AC'],
    'LB_PCD_PPI': ['LB_PCD_PPI','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PCD_PPI','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],
    'LB_PCD_PP':  ['LB_PCD_PP','LB_PP','LB_PCD','LB_EP','LI_PCD_PP','LI_PP','LI_PCD','LI_EP','AC'],
    'LI_I':       ['LI_I','LB_PPI','LB_Q','LB_PCD','LB_EP','LI_PPI','LI_Q','LI_PCD','LI_EP','AC'],

    'B1': ['AC'],
    'B2': ['AC'],
    'AC': ['AC']
}

ORDEM_GLOBAL_SISU = [
    'AC','LB_PPI','LB_PP','LB_I','LB_Q','LB_PCD','LB_EP',
    'LI_PPI','LI_PP','LI_I','LI_Q','LI_PCD','LI_EP',
    'LI_PCD_PPI','LI_PCD_PP','LB_PCD_PPI','LB_PCD_PP',
    'B1','B2'
]

_TODAS_MODALIDADES = ORDEM_GLOBAL_SISU
_MOD_TO_INT = {m: i for i, m in enumerate(_TODAS_MODALIDADES)}
_INT_TO_MOD = {i: m for m, i in _MOD_TO_INT.items()}
_N_MODS = len(_TODAS_MODALIDADES)
_PRIO_MATRIX = np.full((_N_MODS, _N_MODS), 999, dtype=np.int32)
for mod_vaga, prioridades in REMANEJAMENTO.items():
    if mod_vaga not in _MOD_TO_INT:
        continue
    iv = _MOD_TO_INT[mod_vaga]
    for mod_orig in prioridades:
        if mod_orig in _MOD_TO_INT:
            io = _MOD_TO_INT[mod_orig]
            _PRIO_MATRIX[iv, io] = prioridades.index(mod_orig)
MOD_ESPECIFICAS = {'V1','V2','V3','V4','V5','V6','V7'}
MOD_BX = {'B1','B2'}
AC_INT = _MOD_TO_INT['AC']
MOD_ESPECIFICAS_INT = {_MOD_TO_INT[m] for m in MOD_ESPECIFICAS if m in _MOD_TO_INT}

def comparar_notas_np(na, nb) -> bool:
    for i in range(6):
        if na[i] > nb[i]: return True
        if na[i] < nb[i]: return False
    return False

def hospital_prefere_alg1(mod_a_int: int, notas_a: np.ndarray,
                           mod_b_int: int, notas_b: np.ndarray,
                           mod_vaga_int: int) -> bool:
    if mod_vaga_int == AC_INT:
        return comparar_notas_np(notas_a, notas_b)
    ia = _PRIO_MATRIX[mod_vaga_int, mod_a_int] if mod_a_int >= 0 else 999
    ib = _PRIO_MATRIX[mod_vaga_int, mod_b_int] if mod_b_int >= 0 else 999
    if ia < ib: return True
    if ia > ib: return False
    return comparar_notas_np(notas_a, notas_b)

def hospital_prefere_alg2(mod_a_int: int, notas_a: np.ndarray,
                           mod_b_int: int, notas_b: np.ndarray,
                           mod_vaga_int: int) -> bool:
    if mod_vaga_int == AC_INT:
        return comparar_notas_np(notas_a, notas_b)
    pa = 3 if mod_a_int == mod_vaga_int else (2 if mod_a_int != AC_INT else 1)
    pb = 3 if mod_b_int == mod_vaga_int else (2 if mod_b_int != AC_INT else 1)
    if pa > pb: return True
    if pa < pb: return False
    return comparar_notas_np(notas_a, notas_b)

def compute_score_alg1(mod_int: int, notas: tuple, mod_vaga_int: int):
    prio = _PRIO_MATRIX[mod_vaga_int, mod_int] if mod_int >= 0 else 999
    return (-prio, notas)

def compute_score_alg2(mod_int: int, notas: tuple, mod_vaga_int: int):
    pa = 3 if mod_int == mod_vaga_int else (2 if mod_int != AC_INT else 1)
    return (pa, notas)

class CandidatosArray:
    def __init__(self, n: int):
        self.n = n
        self.tem_op = np.zeros((n, 2), dtype=bool)
        self.id_curso = np.full((n, 2), -1, dtype=np.int64)
        self.modalidade = np.full((n, 2), -1, dtype=np.int32)
        self.notas = np.zeros((n, 2, 6), dtype=np.float64)
        self.notas_tuple = [[None, None] for _ in range(n)]
        self.ids = [''] * n

    def get_mod_int(self, idx: int, opcao: int) -> int:
        return int(self.modalidade[idx, opcao])

    def get_notas(self, idx: int, opcao: int) -> np.ndarray:
        return self.notas[idx, opcao]

    def opcao_para_curso(self, idx: int, id_curso: int) -> int:
        if self.tem_op[idx, 0] and self.id_curso[idx, 0] == id_curso:
            return 0
        if self.tem_op[idx, 1] and self.id_curso[idx, 1] == id_curso:
            return 1
        return -1

def elegivel_para_vaga(cand_idx: int, opcao: int, id_curso_vaga: int, mod_vaga_int: int,
                       cands: CandidatosArray, vagas_dict: dict) -> bool:
    chave = (id_curso_vaga, mod_vaga_int)
    if chave not in vagas_dict:
        return False
    if mod_vaga_int == AC_INT:
        return True
    if mod_vaga_int in MOD_ESPECIFICAS_INT:
        if cands.id_curso[cand_idx, opcao] != id_curso_vaga:
            return False
        mod_cand_int = int(cands.modalidade[cand_idx, opcao])
        return _PRIO_MATRIX[mod_vaga_int, mod_cand_int] < 999 if mod_cand_int >= 0 else False
    for op in (0, 1):
        if cands.tem_op[cand_idx, op]:
            mod_op = int(cands.modalidade[cand_idx, op])
            if mod_op >= 0 and mod_op not in MOD_ESPECIFICAS_INT:
                if _PRIO_MATRIX[mod_vaga_int, mod_op] < 999:
                    return True
    return False

def build_all_propostas_alg1(cands: CandidatosArray, elegibilidade_base: list) -> list:
    _pos_global = {m: i for i, m in enumerate(ORDEM_GLOBAL_SISU)}
    propostas_todas = []
    for idx in range(cands.n):
        lista = []
        for opcao, elegiveis in enumerate(elegibilidade_base[idx]):
            if not elegiveis:
                continue
            elegiveis_ord = sorted(
                elegiveis,
                key=lambda cm: _pos_global.get(_INT_TO_MOD.get(cm[1], ''), 999)
            )
            lista.extend(elegiveis_ord)
        propostas_todas.append(lista)
    return propostas_todas

def build_all_propostas_alg2(cands: CandidatosArray, elegibilidade_base: list) -> list:
    propostas_todas = []
    for idx in range(cands.n):
        lista = []
        for opcao, elegiveis in enumerate(elegibilidade_base[idx]):
            if not elegiveis: continue
            id_curso = elegiveis[0][0]
            nao_ac = [cm for cm in elegiveis if cm[1] != AC_INT]
            tem_ac  = (id_curso, AC_INT) in elegiveis
            random.shuffle(nao_ac)
            if tem_ac:
                lista.append((id_curso, AC_INT))
            lista.extend(nao_ac)
        propostas_todas.append(lista)
    return propostas_todas

def build_all_propostas_alg3(cands: CandidatosArray, elegibilidade_base: list, razao_por_vaga: dict) -> list:
    propostas_todas = []
    for idx in range(cands.n):
        lista = []
        for opcao, elegiveis in enumerate(elegibilidade_base[idx]):
            if not elegiveis: continue
            id_curso = elegiveis[0][0]
            nao_ac = [cm for cm in elegiveis if cm[1] != AC_INT]
            tem_ac  = (id_curso, AC_INT) in elegiveis
            nao_ac.sort(key=lambda cm: razao_por_vaga.get(cm, float('inf')))
            if tem_ac:
                lista.append((id_curso, AC_INT))
            lista.extend(nao_ac)
        propostas_todas.append(lista)
    return propostas_todas

def calcular_deficits(vagas_dict: dict, alocacoes: dict) -> dict:
    deficits = {}
    for chave, cap in vagas_dict.items():
        ocupacao = len(alocacoes.get(chave, []))
        deficits[chave] = cap - ocupacao
    return deficits

def build_all_propostas_alg4_deficit(cands: CandidatosArray,
                                     elegibilidade_base: list,
                                     deficits: dict) -> list:
    _ordem_sisu = {m: i for i, m in enumerate(ORDEM_GLOBAL_SISU)}
    propostas_todas = []
    for idx in range(cands.n):
        lista = []
        for opcao, elegiveis in enumerate(elegibilidade_base[idx]):
            if not elegiveis:
                continue
            elegiveis_ord = sorted(
                elegiveis,
                key=lambda cm: (
                    -deficits.get(cm, 0),
                    _ordem_sisu.get(_INT_TO_MOD.get(cm[1], ''), 999)
                )
            )
            lista.extend(elegiveis_ord)
        propostas_todas.append(lista)
    return propostas_todas

def build_all_propostas_alg4b_grupos(cands: CandidatosArray,
                                      elegibilidade_base: list,
                                      deficits: dict) -> list:
    _ordem_sisu = {m: i for i, m in enumerate(ORDEM_GLOBAL_SISU)}
    propostas_todas = []
    for idx in range(cands.n):
        lista = []
        for opcao, elegiveis in enumerate(elegibilidade_base[idx]):
            if not elegiveis:
                continue
            id_curso    = elegiveis[0][0]
            mod_proprio = int(cands.modalidade[idx, opcao])

            propria = [(id_curso, mod_proprio)] if (id_curso, mod_proprio) in elegiveis else []
            remanejo = [
                cm for cm in elegiveis
                if cm[1] != AC_INT and cm[1] != mod_proprio
            ]
            remanejo.sort(key=lambda cm: (
                -deficits.get(cm, 0),
                _ordem_sisu.get(_INT_TO_MOD.get(cm[1], ''), 999)
            ))

            lista.extend(propria)
            lista.extend(remanejo)

            if mod_proprio != AC_INT:
                tem_ac = (id_curso, AC_INT) in elegiveis
                if tem_ac:
                    lista.append((id_curso, AC_INT))

        propostas_todas.append(lista)
    return propostas_todas

def carregar_candidatos(caminho: str, valid_cursos: set) -> CandidatosArray:
    colunas = ['ID_CANDIDATO','ID_CURSO','OPCAO','MODALIDADE_INSCRICAO',
               'NOTA_CANDIDATO','NOTA_R','NOTA_L','NOTA_M','NOTA_CN','NOTA_CH']
    df = pd.read_csv(caminho, usecols=colunas, dtype={'ID_CANDIDATO': str})
    df['MODALIDADE_INSCRICAO'] = df['MODALIDADE_INSCRICAO'].replace({'B1':'AC', 'B2':'AC'})

    # Filtrar apenas cursos validos de Ciencia da Computacao
    df = df[df['ID_CURSO'].isin(valid_cursos)]

    df = df[df['OPCAO'].isin([1, 2])]
    df = df.drop_duplicates(subset=['ID_CANDIDATO','OPCAO'], keep='first')
    df = df.sort_values(['ID_CANDIDATO','OPCAO'])

    df['MOD_INT'] = df['MODALIDADE_INSCRICAO'].map(_MOD_TO_INT).fillna(-1).astype(np.int32)

    ids_unicos = df['ID_CANDIDATO'].unique()
    n = len(ids_unicos)
    id_to_idx = {cid: i for i, cid in enumerate(ids_unicos)}
    df['CAND_IDX'] = df['ID_CANDIDATO'].map(id_to_idx)

    cands = CandidatosArray(n)
    cands.ids = list(ids_unicos)

    notas_cols = ['NOTA_CANDIDATO','NOTA_R','NOTA_L','NOTA_M','NOTA_CN','NOTA_CH']
    for op in (1, 2):
        sub = df[df['OPCAO'] == op]
        if sub.empty:
            continue
        idxs = sub['CAND_IDX'].values
        opcao_i = op - 1
        cands.tem_op[idxs, opcao_i] = True
        cands.id_curso[idxs, opcao_i] = sub['ID_CURSO'].values.astype(np.int64)
        cands.modalidade[idxs, opcao_i] = sub['MOD_INT'].values
        cands.notas[idxs, opcao_i, :] = sub[notas_cols].values.astype(np.float64)

        notas_arr = cands.notas[idxs, opcao_i, :]
        for i, cand_idx in enumerate(idxs):
            cands.notas_tuple[cand_idx][opcao_i] = tuple(notas_arr[i])

    return cands

def precalcular_razoes(vagas_dict: dict, elegibilidade_base: list) -> dict:
    from collections import defaultdict
    contagens = defaultdict(int)
    for elegiveis_op0, elegiveis_op1 in elegibilidade_base:
        for cm in elegiveis_op0: contagens[cm] += 1
        for cm in elegiveis_op1: contagens[cm] += 1

    razao = {}
    for chave, cnt in contagens.items():
        vagas = vagas_dict.get(chave, 0)
        if vagas > 0:
            razao[chave] = cnt / vagas
    return razao

def gale_shapley(cands: CandidatosArray, vagas_dict: dict,
                 propostas: list,
                 compute_score,
                 verbose: bool = False):
    n = cands.n
    idx_prop = np.zeros(n, dtype=np.int32)
    alocado = np.zeros(n, dtype=bool)
    alocacoes = {k: [] for k in vagas_dict}
    capacidades = dict(vagas_dict)
    fila = deque(range(n))

    n_props = n_aloc_dir = n_trocas = n_sem_vaga = n_log = 0

    while fila:
        idx = fila.popleft()
        if alocado[idx]:
            continue

        if idx_prop[idx] >= len(propostas[idx]):
            continue

        id_curso, mod_vaga_int = propostas[idx][idx_prop[idx]]
        idx_prop[idx] += 1
        n_props += 1
        chave = (id_curso, mod_vaga_int)

        if chave not in alocacoes:
            n_sem_vaga += 1
            if idx_prop[idx] < len(propostas[idx]):
                fila.append(idx)
            continue

        op = 0 if cands.id_curso[idx, 0] == id_curso else 1

        melhor_mod = int(cands.modalidade[idx, op])
        melhor_prio = _PRIO_MATRIX[mod_vaga_int, melhor_mod] if melhor_mod >= 0 else 999
        other_op = 1 - op
        if cands.tem_op[idx, other_op]:
            mod_other = int(cands.modalidade[idx, other_op])
            if mod_other >= 0 and mod_other not in MOD_ESPECIFICAS_INT:
                if _PRIO_MATRIX[mod_vaga_int, mod_other] < melhor_prio:
                    melhor_mod = mod_other

        notas_novo = cands.notas_tuple[idx][op]
        score_novo = compute_score(melhor_mod, notas_novo, mod_vaga_int)
        item_novo = (score_novo, idx, melhor_mod)

        lista = alocacoes[chave]
        cap = capacidades[chave]

        if len(lista) < cap:
            heapq.heappush(lista, item_novo)
            alocado[idx] = True
            n_aloc_dir += 1
        else:
            if score_novo > lista[0][0]:
                pior_item = heapq.heappushpop(lista, item_novo)
                alocado[idx] = True
                pior_idx = pior_item[1]
                alocado[pior_idx] = False
                n_trocas += 1
                if idx_prop[pior_idx] < len(propostas[pior_idx]):
                    fila.append(pior_idx)
            else:
                if idx_prop[idx] < len(propostas[idx]):
                    fila.append(idx)

    total = sum(len(v) for v in alocacoes.values())
    metricas = {
        'alocados': total,
        'propostas': n_props,
        'aloc_dir': n_aloc_dir,
        'trocas': n_trocas,
        'sem_vaga': n_sem_vaga,
        'prop_p_cand': round(n_props / n, 2) if n else 0,
    }
    alocacoes_limpas = {k: [item[1] for item in v] for k, v in alocacoes.items()}
    return total, metricas, alocacoes_limpas

def normalize_course_name(value):
    if pd.isna(value):
        return ""
    s = str(value).lower().strip()
    for a, b in [("á", "a"), ("à", "a"), ("ã", "a"), ("â", "a"), 
                 ("ç", "c"), ("é", "e"), ("ê", "e"), ("í", "i"), 
                 ("ó", "o"), ("ô", "o"), ("ú", "u"), ("ü", "u")]:
        s = s.replace(a, b)
    return s

def is_exact_ciencia_da_computacao_course(name):
    return normalize_course_name(name) == "ciencia da computacao"

def main():
    print("="*70)
    print("SIMULAÇÃO SISU 2023 — CIÊNCIA DA COMPUTAÇÃO APENAS")
    print(f"Rodadas Algoritmo 2 (RANDOM): {K_RODADAS}")
    print("="*70)

    print("\nPASSO 1: Carregando vagas de Ciência da Computação...")
    t0 = time.time()
    df_vagas = pd.read_csv(CAMINHO_VAGAS,
                           usecols=['ID_CURSO','NO_CURSO','MODALIDADE','QT_VAGAS_CONCORRENCIA'])
    df_vagas = df_vagas[df_vagas['QT_VAGAS_CONCORRENCIA'] > 0].copy()
    
    # Filtra apenas Ciência da Computação
    df_vagas = df_vagas[df_vagas['NO_CURSO'].apply(is_exact_ciencia_da_computacao_course)].copy()
    df_vagas['MODALIDADE'] = df_vagas['MODALIDADE'].replace({'B1':'AC', 'B2':'AC'})
    
    # Adiciona as vagas específicas de forma que não sejam descartadas
    global _MOD_TO_INT, _INT_TO_MOD, _N_MODS, _PRIO_MATRIX, MOD_ESPECIFICAS_INT
    unique_mods_in_data = df_vagas['MODALIDADE'].unique()
    for mod in unique_mods_in_data:
        if mod not in _MOD_TO_INT:
            new_idx = len(ORDEM_GLOBAL_SISU)
            ORDEM_GLOBAL_SISU.append(mod)
            _MOD_TO_INT[mod] = new_idx
            _INT_TO_MOD[new_idx] = mod
            
            # Atualiza matriz de prioridade e N_MODS
            _N_MODS = len(ORDEM_GLOBAL_SISU)
            new_prio_matrix = np.full((_N_MODS, _N_MODS), 999, dtype=np.int32)
            new_prio_matrix[:_PRIO_MATRIX.shape[0], :_PRIO_MATRIX.shape[1]] = _PRIO_MATRIX
            _PRIO_MATRIX = new_prio_matrix
            
            # Se for específica (V1..V7), atualiza o set
            if mod in MOD_ESPECIFICAS:
                MOD_ESPECIFICAS_INT.add(new_idx)
                # Configura prioridade de V-modalidades para si mesmo
                _PRIO_MATRIX[new_idx, new_idx] = 0

    df_vagas['MOD_INT'] = df_vagas['MODALIDADE'].map(_MOD_TO_INT)
    df_vagas = df_vagas.dropna(subset=['MOD_INT'])
    df_vagas['MOD_INT'] = df_vagas['MOD_INT'].astype(np.int32)

    vagas_dict = {
        (int(r.ID_CURSO), int(r.MOD_INT)): int(r.QT_VAGAS_CONCORRENCIA)
        for r in df_vagas.itertuples(index=False)
    }
    valid_cursos = set(df_vagas['ID_CURSO'].unique())
    total_vagas = sum(vagas_dict.values())
    print(f"   Total de vagas: {total_vagas:,}")
    print(f"   Cursos/Modalidades (Hospitais): {len(vagas_dict):,}")
    print(f"    {time.time()-t0:.2f}s")

    print("\nPASSO 2: Carregando candidatos de Ciência da Computação...")
    t0 = time.time()
    cands = carregar_candidatos(CAMINHO_CONCORRENCIA, valid_cursos)
    n_cands = cands.n
    print(f"   Candidatos únicos: {n_cands:,}")
    print(f"    {time.time()-t0:.2f}s")

    print("\nPASSO 3: Pré-calculando elegibilidade base...")
    t0 = time.time()
    elegibilidade_base = []
    for i in range(n_cands):
        elegiveis_op0, elegiveis_op1 = [], []
        for opcao in (0, 1):
            if cands.tem_op[i, opcao]:
                id_curso = int(cands.id_curso[i, opcao])
                for mod_int in range(_N_MODS):
                    if elegivel_para_vaga(i, opcao, id_curso, mod_int, cands, vagas_dict):
                        if opcao == 0: elegiveis_op0.append((id_curso, mod_int))
                        else: elegiveis_op1.append((id_curso, mod_int))
        elegibilidade_base.append((elegiveis_op0, elegiveis_op1))
    print(f"    {time.time()-t0:.2f}s")

    print("\nPASSO 4: Pré-cômputo das razões para Algoritmo 3 (LCF)...")
    t0 = time.time()
    razao_por_vaga = precalcular_razoes(vagas_dict, elegibilidade_base)
    print(f"   Combinações com elegíveis: {len(razao_por_vaga)}")
    print(f"    {time.time()-t0:.2f}s")

    print("\n" + "="*70)
    print("ALGORITMO 1: SISU (determinístico)")
    t1 = time.time()
    propostas1 = build_all_propostas_alg1(cands, elegibilidade_base)
    res1, met1, aloc_sisu = gale_shapley(cands, vagas_dict, propostas1,
                                         compute_score_alg1, verbose=VERBOSE)
    t1 = time.time() - t1
    print(f"\n   Alocados: {res1:,} ({res1/total_vagas*100:.3f}%)")
    print(f"   Tempo: {t1:.3f}s | Propostas: {met1['propostas']:,} | Trocas: {met1['trocas']:,}")

    print("\n" + "="*70)
    print(f"ALGORITMO 2: RANDOM ({K_RODADAS} rodadas dinâmicas)")
    res2_list = []
    for i in range(K_RODADAS):
        random.seed(i)
        propostas2 = build_all_propostas_alg2(cands, elegibilidade_base)
        total, _, aloc_tmp = gale_shapley(cands, vagas_dict, propostas2, compute_score_alg2, verbose=False)
        res2_list.append((total, aloc_tmp))
    totais2 = [t for t, _ in res2_list]
    aloc_random_best = max(res2_list, key=lambda x: x[0])[1]
    media2 = np.mean(totais2)
    desvio2 = np.std(totais2)
    min2 = min(totais2)
    max2 = max(totais2)
    res2_list = totais2
    print(f"\n   Média: {media2:,.3f} ±{desvio2:.3f} | Min: {min2:,} | Max: {max2:,}")

    print("\n" + "="*70)
    print("ALGORITMO 3: LCF (determinístico)")
    t3 = time.time()
    propostas3 = build_all_propostas_alg3(cands, elegibilidade_base, razao_por_vaga)
    res3, met3, aloc_lcf = gale_shapley(cands, vagas_dict, propostas3,
                                       compute_score_alg2, verbose=False)
    t3 = time.time() - t3
    print(f"\n   Alocados: {res3:,} ({res3/total_vagas*100:.3f}%)")
    print(f"   Tempo: {t3:.3f}s | Propostas: {met3['propostas']:,} | Trocas: {met3['trocas']:,}")

    print("\n" + "="*70)
    print("ALGORITMO 4: ODF (determinístico)")
    deficits = calcular_deficits(vagas_dict, aloc_sisu)
    n_ociosas = sum(1 for d in deficits.values() if d > 0)
    print(f"   Déficits do SISU: {n_ociosas:,} vagas ociosas "
          f"({n_ociosas/len(vagas_dict)*100:.1f}% das combinações)\n")

    print("   [ODF-A] Ordem global por déficit (AC incluso)")
    t4a = time.time()
    props4a = build_all_propostas_alg4_deficit(cands, elegibilidade_base, deficits)
    res4a, met4a, aloc_odfa = gale_shapley(cands, vagas_dict, props4a,
                                           compute_score_alg1, verbose=False)
    t4a = time.time() - t4a
    print(f"   Alocados: {res4a:,} ({res4a/total_vagas*100:.3f}%)"
          f"  |  {t4a:.3f}s  |  Trocas: {met4a['trocas']:,}")

    print("   [ODF] Grupos: própria cota primeiro, remanejamento por déficit, AC por último")
    t4b = time.time()
    props4b = build_all_propostas_alg4b_grupos(cands, elegibilidade_base, deficits)
    res4b, met4b, aloc_odfb = gale_shapley(cands, vagas_dict, props4b,
                                            compute_score_alg1, verbose=False)
    t4b = time.time() - t4b
    print(f"   Alocados: {res4b:,} ({res4b/total_vagas*100:.3f}%)"
          f"  |  {t4b:.3f}s  |  Trocas: {met4b['trocas']:,}")

    res4_melhor = max(res4a, res4b)
    nome4_melhor = {res4a: 'ODF-A', res4b: 'ODF'}[res4_melhor]

    print("\n" + "="*70)
    print("RESULTADOS CONSOLIDADOS (CIÊNCIA DA COMPUTAÇÃO — SISU 2023)")
    print(f"   Vagas totais: {total_vagas:,}")
    print(f"   Candidatos: {n_cands:,}")
    print(f"   SISU:           {res1:,}  ({res1/total_vagas*100:.3f}%)")
    print(f"   RANDOM (máximo):{max2:,}  ({max2/total_vagas*100:.3f}%)")
    print(f"   LCF:            {res3:,}  ({res3/total_vagas*100:.3f}%)")
    print(f"   ODF:   {res4_melhor:,}  ({res4_melhor/total_vagas*100:.3f}%)")

    # Plotando o histograma
    todos_vals = res2_list + [res1, res3, res4_melhor]
    lim_min = min(todos_vals) - 10
    lim_max = max(todos_vals) + 10
    plt.figure(figsize=(12, 6))
    
    plt.hist(res2_list, bins=8, alpha=0.7, color='steelblue',
             edgecolor='black', label='RANDOM (Frequência)')
             
    plt.axvline(max2, color='green', linestyle='--', linewidth=2.0, label=f'RANDOM (Máximo): {max2:,}')
    plt.axvline(res1, color='red', linestyle='-', linewidth=2.5, label=f'SISU: {res1:,}')
    plt.axvline(res3, color='purple', linestyle='-.', linewidth=1.8, label=f'LCF: {res3:,}')
    plt.axvline(res4_melhor, color='orange', linestyle='--', linewidth=2.5, label=f'ODF: {res4_melhor:,}')
    
    plt.xlim(lim_min, lim_max)
    plt.ticklabel_format(useOffset=False, style='plain', axis='both')
    plt.xlabel('Candidatos Alocados')
    plt.ylabel('Frequência')
    plt.title(f'Comparação de Algoritmos — Ciência da Computação (SISU 2023)\n'
              f'(n={n_cands:,} candidatos | {total_vagas:,} vagas)')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('histograma_comparativo_cc.png', dpi=150)
    print("\n   Gráfico salvo: histograma_comparativo_cc.png")

if __name__ == "__main__":
    main()
