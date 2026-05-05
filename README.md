# Análise Epidemiológica e Clusterização: Dengue Goiânia 2024

Este projeto realiza uma **Análise Exploratória de Dados (EDA)** e aplicação de **Machine Learning (Clustering)** sobre os dados reais de Dengue do município de Goiânia, extraídos diretamente do DATASUS via PySUS.

## 🚀 Objetivo
Identificar padrões de vulnerabilidade e perfis de risco por bairro para auxiliar na tomada de decisão em saúde pública, focando no tempo de resposta do sistema de saúde (atraso de notificação) e perfis demográficos.

## 🛠️ Tecnologias Utilizadas
- **Python 3.10+**
- **PySUS**: Extração de microdados do DATASUS (.dbc para .csv).
- **Pandas & NumPy**: Manipulação e limpeza de dados.
- **Scikit-Learn**: Normalização (StandardScaler) e Clustering (K-Means).
- **RapidFuzz**: Limpeza de strings e padronização de nomes de bairros por similaridade.
- **Seaborn & Matplotlib**: Visualização de dados.

## 📊 Metodologia
1. **Data Ingestion**: Download automatizado dos dados do SINAN (Sistema de Informação de Agravos de Notificação).
2. **Data Cleaning**: 
   - Tratamento de idades codificadas.
   - Cálculo da latência de notificação ($Data_{Notificação} - Data_{Sintomas}$).
   - Filtro geográfico por código IBGE (520870).
3. **Fuzzy Matching**: Padronização dos nomes dos bairros para mitigar erros de preenchimento manual.
4. **Clustering**: Agrupamento dos bairros em 3 níveis de criticidade baseados em:
   - Volume de casos (Incidência).
   - Tempo médio de atraso (Acesso à saúde).
   - Média de idade (Risco biológico).

## 📈 Resultados
O projeto gera insights sobre quais bairros possuem maior "silêncio epidemiológico" (alto volume com grande atraso) e quais necessitam de intervenções imediatas de controle de vetores.

## 📥 Como executar
1. Execute o ambiente python 3.12 ou 3.13
2. Instale as dependências:
   ```bash
   pip install pysus pandas scikit-learn rapidfuzz matplotlib seaborn
