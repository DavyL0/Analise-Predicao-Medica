import pandas as pd
import numpy as np
from pysus import SINAN
from rapidfuzz import process, utils
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. EXTRAÇÃO E FILTRAGEM ---
print("Iniciando extração de dados do DATASUS...")
try:
    # Baixando dados de Goiás, 2024 (Sistema de Dengue)
    df_go = SINAN.download('DENG', state='GO', year=2024).to_dataframe()
    # Código IBGE Goiânia: 520870
    df = df_go[df_go['ID_MN_RESI'] == '520870'].copy()
except Exception as e:
    print(f"Erro ao baixar dados: {e}")
    # Fallback para exemplo estrutural caso o FTP esteja instável
    exit()

# --- 2. LIMPEZA E ENGENHARIA DE ATRIBUTOS ---
def converter_idade(n):
    if pd.isna(n): return np.nan
    if n >= 4000: return n - 4000
    if n >= 3000: return (n - 3000) / 12
    return 0

df['idade_anos'] = df['NU_IDADE_N'].apply(converter_idade)
df['DT_SIN_PRI'] = pd.to_datetime(df['DT_SIN_PRI'], errors='coerce')
df['DT_NOTIFIC'] = pd.to_datetime(df['DT_NOTIFIC'], errors='coerce')
df['dias_atraso_notif'] = (df['DT_NOTIFIC'] - df['DT_SIN_PRI']).dt.days

# Limpeza de outliers e inconsistências
df = df[(df['dias_atraso_notif'] >= 0) & (df['dias_atraso_notif'] <= 60)]
df = df.dropna(subset=['idade_anos', 'dias_atraso_notif', 'NM_BAIRRO'])

# --- 3. PADRONIZAÇÃO DE BAIRROS (FUZZY MATCHING) ---
bairros_referencia = ["SETOR BUENO", "SETOR OESTE", "JARDIM GUANABARA", "SETOR SUL", 
                      "SETOR CENTRAL", "JARDIM AMERICA", "PARQUE AMAZONIA", "SETOR LESTE UNIVERSITARIO"]

def match_bairro(nome):
    res = process.extractOne(nome.upper(), bairros_referencia, processor=utils.default_process)
    return res[0] if res and res[1] >= 85 else nome.upper()

df['NM_BAIRRO_LIMPO'] = df['NM_BAIRRO'].apply(match_bairro)

# --- 4. AGRUPAMENTO (CLUSTERING) POR BAIRRO ---
geo_stats = df.groupby('NM_BAIRRO_LIMPO').agg({
    'idade_anos': 'mean',
    'dias_atraso_notif': 'mean',
    'ID_MN_RESI': 'count'
}).rename(columns={'ID_MN_RESI': 'total_casos'})

# Normalização
scaler = StandardScaler()
X_scaled = scaler.fit_transform(geo_stats)

# KMeans
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
geo_stats['cluster_risco'] = kmeans.fit_predict(X_scaled)

# --- 5. VISUALIZAÇÃO ---
plt.style.use('ggplot')
fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# Gráfico de Dispersão dos Perfis
sns.scatterplot(data=geo_stats, x='total_casos', y='dias_atraso_notif', 
                hue='cluster_risco', size='idade_anos', palette='viridis', ax=ax[0])
ax[0].set_title('Clusters de Risco Epidemiológico por Bairro')

# Top 10 Bairros Críticos
top_10 = geo_stats.sort_values('total_casos', ascending=False).head(10)
sns.barplot(x=top_10['total_casos'], y=top_10.index, palette='Reds_r', ax=ax[1])
ax[1].set_title('Top 10 Bairros com Maior Volume de Casos - Goiânia 2024')

plt.tight_layout()
plt.savefig('analise_dengue_goiania.png')
print("Análise concluída. Resultados salvos em 'analise_dengue_goiania.png'.")