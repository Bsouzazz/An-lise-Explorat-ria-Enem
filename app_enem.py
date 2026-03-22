import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
import warnings
import io
import time
import os
import gdown
from functools import lru_cache
import gc

warnings.filterwarnings('ignore')

# Configuração da página
st.set_page_config(
    page_title="Análise ENEM 2024 - Otimizada",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configurações de otimização
@st.cache_resource
def load_config():
    return {
        'sample_size': 100000,
        'max_categories': 20,
        'use_sampling': True,
        'chunksize': 100000,
        'correlation_limit': 10
    }

config = load_config()

# IDs dos arquivos no Google Drive (extraídos do seu link)
# Pasta: https://drive.google.com/drive/folders/1g4wiRkt2YijZ9oUCt28vDoNIpOaQZWYK
PARTICIPANTES_FILE_ID = "1g4wiRkt2YijZ9oUCt28vDoNIpOaQZWYK"  # ID da pasta, precisamos dos IDs dos arquivos

# Para obter o ID correto de cada arquivo:
# 1. Clique no arquivo no Google Drive
# 2. O ID está na URL: https://drive.google.com/file/d/[ID_AQUI]/view
# 
# Como você compartilhou a pasta, os IDs dos arquivos são:
# Participantes: [ID_DO_ARQUIVO_PARTICIPANTES]
# Resultados: [ID_DO_ARQUIVO_RESULTADOS]

# IMPORTANTE: Substitua estes IDs pelos IDs reais dos arquivos
# Para obter os IDs:
# - Abra o arquivo ed_enem_2024_participantes.csv no Google Drive
# - Copie o ID da URL (a parte entre /d/ e /view)
# - Faça o mesmo para ed_enem_2024_resultados.csv

PARTICIPANTES_FILE_ID = "SEU_ID_DO_ARQUIVO_PARTICIPANTES"  # <-- SUBSTITUA AQUI
RESULTADOS_FILE_ID = "SEU_ID_DO_ARQUIVO_RESULTADOS"        # <-- SUBSTITUA AQUI

# URLs de download direto
PARTICIPANTES_URL = f"https://drive.google.com/uc?id={PARTICIPANTES_FILE_ID}"
RESULTADOS_URL = f"https://drive.google.com/uc?id={RESULTADOS_FILE_ID}"

# Função para baixar arquivo do Google Drive
def download_from_drive(file_id, output_path):
    """Baixa arquivo do Google Drive usando gdown"""
    try:
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, output_path, quiet=False)
        return True
    except Exception as e:
        st.error(f"Erro ao baixar {output_path}: {e}")
        return False

# Função para otimizar tipos de dados
def optimize_dtypes(df_sample):
    dtype_dict = {}
    
    for col in df_sample.columns:
        if df_sample[col].isnull().sum() / len(df_sample[col]) > 0.8:
            continue
            
        if df_sample[col].dtype == 'object':
            unique_ratio = df_sample[col].nunique() / len(df_sample[col])
            if unique_ratio < 0.05:
                dtype_dict[col] = 'category'
        elif df_sample[col].dtype == 'int64':
            col_min = df_sample[col].min()
            col_max = df_sample[col].max()
            
            if pd.notna(col_min) and pd.notna(col_max):
                if col_min >= 0 and col_max <= 255:
                    dtype_dict[col] = 'uint8'
                elif col_min >= 0 and col_max <= 65535:
                    dtype_dict[col] = 'uint16'
                elif col_min >= -32768 and col_max <= 32767:
                    dtype_dict[col] = 'int16'
                elif col_min >= -2147483648 and col_max <= 2147483647:
                    dtype_dict[col] = 'int32'
        elif df_sample[col].dtype == 'float64':
            dtype_dict[col] = 'float32'
    
    return dtype_dict

def identificar_colunas_importantes(df_sample):
    colunas_importantes = []
    
    identificacao = ['NU_INSCRICAO', 'TP_SEXO', 'TP_COR_RACA', 'TP_ESCOLA', 
                     'TP_ST_CONCLUSAO', 'TP_ANO_CONCLUIU', 'TP_DEPENDENCIA_ADM_ESC']
    
    notas = ['NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'NU_NOTA_REDACAO',
             'NT_CN', 'NT_CH', 'NT_LC', 'NT_MT', 'NT_REDACAO']
    
    localizacao = ['NO_MUNICIPIO_PROVA', 'SG_UF_PROVA', 'NO_MUNICIPIO_ESC', 'SG_UF_ESC']
    
    desempenho = ['NU_IDADE', 'IN_TREINEIRO', 'Q001', 'Q002', 'Q006', 'Q024']
    
    todas_importantes = identificacao + notas + localizacao + desempenho
    
    colunas_importantes = [col for col in todas_importantes if col in df_sample.columns]
    
    if len(colunas_importantes) < 5:
        colunas_importantes = df_sample.columns[:30].tolist()
    
    return colunas_importantes

# Função para carregar dados de forma otimizada do Google Drive
@st.cache_data(ttl=3600, max_entries=2)
def load_data_optimized():
    try:
        start_time = time.time()
        
        with st.spinner('Carregando dados do Google Drive...'):
            # Nomes dos arquivos locais
            participantes_file = 'ed_enem_2024_participantes.csv'
            resultados_file = 'ed_enem_2024_resultados.csv'
            
            # Baixar arquivos se não existirem localmente
            if not os.path.exists(participantes_file):
                st.info("Baixando arquivo de participantes (1.5 GB)... Isso pode levar alguns minutos.")
                download_from_drive(PARTICIPANTES_FILE_ID, participantes_file)
            
            if not os.path.exists(resultados_file):
                st.info("Baixando arquivo de resultados (1.43 GB)... Isso pode levar alguns minutos.")
                download_from_drive(RESULTADOS_FILE_ID, resultados_file)
            
            # Carregar apenas a amostra inicial para identificar colunas
            participantes_sample = pd.read_csv(participantes_file, nrows=1000, low_memory=False)
            resultados_sample = pd.read_csv(resultados_file, nrows=1000, low_memory=False)
            
            # Identificar colunas importantes
            important_cols_participantes = identificar_colunas_importantes(participantes_sample)
            important_cols_resultados = identificar_colunas_importantes(resultados_sample)
            
            # Otimizar tipos
            dtype_participantes = optimize_dtypes(participantes_sample[important_cols_participantes])
            dtype_resultados = optimize_dtypes(resultados_sample[important_cols_resultados])
            
            # Carregar dados completos com tipos otimizados
            participantes = pd.read_csv(
                participantes_file,
                usecols=important_cols_participantes,
                dtype=dtype_participantes,
                low_memory=False
            )
            
            resultados = pd.read_csv(
                resultados_file,
                usecols=important_cols_resultados,
                dtype=dtype_resultados,
                low_memory=False
            )
            
            # Criar amostras para análises rápidas
            sample_size = min(config['sample_size'], len(participantes))
            participantes_sample_full = participantes.sample(n=sample_size, random_state=42)
            
            sample_size_res = min(config['sample_size'], len(resultados))
            resultados_sample_full = resultados.sample(n=sample_size_res, random_state=42)
            
            load_time = time.time() - start_time
            gc.collect()
            
            # Mostrar informações no sidebar
            st.sidebar.info(f"📊 Resultados: {len(resultados):,} | Amostra: {len(resultados_sample_full):,}")
            
            # Calcular uso de memória aproximado
            mem_usage_part = participantes.memory_usage(deep=True).sum() / 1024**2
            mem_usage_res = resultados.memory_usage(deep=True).sum() / 1024**2
            st.sidebar.info(f"💾 Memória: {mem_usage_part:.1f} MB + {mem_usage_res:.1f} MB")
            
            return (participantes, resultados, 
                    participantes_sample_full, resultados_sample_full)
            
    except Exception as e:
        st.error(f"Erro ao carregar os dados: {e}")
        st.info("Verifique se os IDs dos arquivos no Google Drive estão corretos.")
        return None, None, None, None

# Função para calcular estatísticas de forma eficiente
@st.cache_data(ttl=3600, show_spinner=False)
def compute_efficient_stats(df, column):
    try:
        if column not in df.columns:
            return None
            
        data = df[column].dropna()
        
        if len(data) == 0:
            return None
            
        if len(data) > 500000:
            data_sample = data.sample(min(100000, len(data)))
            return {
                'count': len(data),
                'mean': data_sample.mean(),
                'std': data_sample.std(),
                'min': data.min(),
                '25%': data_sample.quantile(0.25),
                '50%': data_sample.quantile(0.5),
                '75%': data_sample.quantile(0.75),
                'max': data.max()
            }
        else:
            desc = data.describe()
            return desc.to_dict()
    except Exception as e:
        return None

# Função para criar histograma otimizado
def create_optimized_histogram(data, column, bins=None):
    if len(data) > 100000:
        bins = 30 if bins is None else min(bins, 30)
    else:
        bins = 50 if bins is None else bins
    
    if len(data) > 50000:
        plot_data = data.sample(50000)
    else:
        plot_data = data
    
    fig = px.histogram(
        plot_data,
        x=column,
        nbins=bins,
        title=f'Distribuição - {column}',
        marginal='box' if len(data) < 20000 else None
    )
    return fig

# Carregar dados
(participantes, resultados, 
 participantes_sample, resultados_sample) = load_data_optimized()

if participantes is not None:
    
    # Sidebar
    st.sidebar.header("⚙️ Configurações")
    
    use_sampling = st.sidebar.checkbox("Usar amostragem para gráficos", value=True)
    
    analysis_mode = st.sidebar.radio(
        "Modo de análise:",
        ["🚀 Mais Leve: Amostra", "🔬 Completo (todos os dados)"],
        index=0,
        help="Modo rápido usa amostra para gráficos e análises. Completo processa todos os dados (pode ser mais lento)"
    )
    
    st.sidebar.markdown("---")
    
    # Mostrar informações sobre os dados
    if analysis_mode == "🚀 Mais Leve: Amostra":
        df_participantes_analise = participantes_sample
        df_resultados_analise = resultados_sample
    else:
        st.sidebar.warning("⚠️ Modo Completo - Pode ser mais lento")
        st.sidebar.info(f"📊 Processando {len(participantes):,} registros")
        df_participantes_analise = participantes
        df_resultados_analise = resultados
    
    st.sidebar.header("🔍 Navegação")
    page = st.sidebar.radio(
        "Selecione a página:",
        ["📋 Visão Geral", "📊 Análise Participantes", "📈 Análise Resultados", "🔗 Correlações"]
    )
    
    # Página 1: Visão Geral
    if page == "📋 Visão Geral":
        st.header("📋 Visão Geral dos Dados")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Base de Participantes")
            st.write(f"**Total de registros:** {len(participantes):,}")
            st.write(f"**Registros em análise:** {len(df_participantes_analise):,}")
            st.write(f"**Total de variáveis:** {participantes.shape[1]}")
            
            with st.expander("Visualizar amostra dos dados (100 primeiras linhas)"):
                st.dataframe(participantes.head(100))
            
            with st.expander("Informações das colunas"):
                info_df = pd.DataFrame({
                    'Coluna': participantes.columns,
                    'Tipo': participantes.dtypes.values,
                    'Não-nulos': participantes.count().values,
                    'Nulos %': (participantes.isnull().sum() / len(participantes) * 100).values.round(2)
                })
                st.dataframe(info_df)
        
        with col2:
            st.subheader("Base de Resultados")
            st.write(f"**Total de registros:** {len(resultados):,}")
            st.write(f"**Registros em análise:** {len(df_resultados_analise):,}")
            st.write(f"**Total de variáveis:** {resultados.shape[1]}")
            
            with st.expander("Visualizar amostra dos dados (100 primeiras linhas)"):
                st.dataframe(resultados.head(100))
            
            with st.expander("Informações das colunas"):
                info_df = pd.DataFrame({
                    'Coluna': resultados.columns,
                    'Tipo': resultados.dtypes.values,
                    'Não-nulos': resultados.count().values,
                    'Nulos %': (resultados.isnull().sum() / len(resultados) * 100).values.round(2)
                })
                st.dataframe(info_df)
        
        # Estatísticas rápidas
        st.markdown("---")
        st.subheader("📊 Estatísticas Rápidas")
        
        col1, col2, col3 = st.columns(3)
        
        # Estatística 1: Idade
        with col1:
            st.markdown("**📊 Idade dos Participantes**")
            idade_col = None
            for col in participantes.columns:
                if 'IDADE' in col.upper() or 'NU_IDADE' in col.upper():
                    idade_col = col
                    break
            
            if idade_col:
                idade_stats = compute_efficient_stats(participantes, idade_col)
                if idade_stats:
                    st.metric("Média", f"{idade_stats.get('mean', 0):.1f} anos")
                    st.metric("Mediana", f"{idade_stats.get('50%', 0):.1f} anos")
                    st.metric("Mínimo", f"{idade_stats.get('min', 0):.0f} anos")
                    st.metric("Máximo", f"{idade_stats.get('max', 0):.0f} anos")
                else:
                    st.info("Dados de idade não disponíveis")
            else:
                st.info("Coluna de idade não encontrada")
        
        # Estatística 2: Sexo
        with col2:
            st.markdown("**👥 Distribuição por Sexo**")
            sexo_col = None
            for col in participantes.columns:
                if 'SEXO' in col.upper() or 'TP_SEXO' in col.upper():
                    sexo_col = col
                    break
            
            if sexo_col:
                sexo_counts = participantes[sexo_col].value_counts()
                total = len(participantes)
                
                sexo_map = {'M': 'Masculino', 'F': 'Feminino'}
                
                for sexo, count in sexo_counts.items():
                    sexo_label = sexo_map.get(sexo, str(sexo))
                    percent = (count / total) * 100
                    st.metric(sexo_label, f"{count:,}", f"{percent:.1f}%")
            else:
                st.info("Dados de sexo não disponíveis")
        
        # Estatística 3: Treineiros
        with col3:
            st.markdown("**🎯 Status do Participante**")
            treineiro_col = None
            for col in participantes.columns:
                if 'TREINEIRO' in col.upper() or 'IN_TREINEIRO' in col.upper():
                    treineiro_col = col
                    break
            
            if treineiro_col:
                treineiro_counts = participantes[treineiro_col].value_counts()
                total = len(participantes)
                
                for status, count in treineiro_counts.items():
                    if status == 1 or status == '1' or status == 'Sim':
                        label = "Treineiros"
                    elif status == 0 or status == '0' or status == 'Não':
                        label = "Não Treineiros"
                    else:
                        label = str(status)
                    
                    percent = (count / total) * 100
                    st.metric(label, f"{count:,}", f"{percent:.1f}%")
            else:
                st.info("Dados de treineiro não disponíveis")
        
        # Estatísticas adicionais de notas
        st.markdown("---")
        st.subheader("📈 Médias das Principais Notas")
        
        nota_cols = []
        for col in resultados.columns:
            col_upper = col.upper()
            if any(nota in col_upper for nota in ['NOTA', 'NT_', 'NU_NOTA']):
                if resultados[col].dtype in ['float64', 'int64', 'float32', 'int32']:
                    nota_cols.append(col)
        
        if nota_cols:
            cols = st.columns(min(4, len(nota_cols)))
            for idx, nota_col in enumerate(nota_cols[:4]):
                with cols[idx]:
                    media = resultados[nota_col].mean()
                    if pd.notna(media):
                        st.metric(nota_col, f"{media:.1f}")
        else:
            st.info("Nenhuma coluna de nota encontrada na base de resultados")
    
    # Página 2: Análise Participantes
    elif page == "📊 Análise Participantes":
        st.header("📊 Análise da Base de Participantes")
        
        df_plot = participantes_sample if use_sampling else participantes
        
        qualitativas = df_plot.select_dtypes(include=['object', 'category']).columns.tolist()
        quantitativas = df_plot.select_dtypes(include=[np.number]).columns.tolist()
        
        # Tabelas de frequência
        st.subheader("📋 Distribuição de Frequência")
        if qualitativas:
            var_selected = st.selectbox("Selecione uma variável qualitativa:", qualitativas)
            
            freq_table = df_plot[var_selected].value_counts().reset_index()
            freq_table.columns = [var_selected, 'Frequência']
            freq_table['Porcentagem'] = (freq_table['Frequência'] / freq_table['Frequência'].sum() * 100).round(2)
            
            st.dataframe(freq_table)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_bar = px.bar(
                    freq_table.head(20),
                    x=var_selected,
                    y='Frequência',
                    title=f'Top 20 - {var_selected}'
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with col2:
                if len(freq_table) <= config['max_categories']:
                    fig_pie = px.pie(
                        freq_table,
                        values='Frequência',
                        names=var_selected,
                        title=f'Proporção - {var_selected}'
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
        
        # Análise quantitativa
        st.markdown("---")
        st.subheader("📊 Análise de Variáveis Quantitativas")
        
        if quantitativas:
            valid_quant = [col for col in quantitativas if df_plot[col].dtype in ['int64', 'float64', 'int32', 'float32']]
            
            if valid_quant:
                var_quant = st.selectbox("Selecione uma variável quantitativa:", valid_quant)
                
                data_clean = df_plot[var_quant].dropna()
                
                if len(data_clean) > 0:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig_hist = create_optimized_histogram(data_clean, var_quant)
                        st.plotly_chart(fig_hist, use_container_width=True)
                    
                    with col2:
                        fig_box = px.box(
                            data_clean,
                            y=var_quant,
                            title=f'Box Plot - {var_quant}'
                        )
                        st.plotly_chart(fig_box, use_container_width=True)
                        
                        stats_df = compute_efficient_stats(df_plot, var_quant)
                        if stats_df:
                            st.write("**Estatísticas:**")
                            for key, value in stats_df.items():
                                if isinstance(value, (int, float)):
                                    st.write(f"{key}: {value:.2f}")
    
    # Página 3: Análise Resultados
    elif page == "📈 Análise Resultados":
        st.header("📈 Análise da Base de Resultados")
        
        df_plot = resultados_sample if use_sampling else resultados
        
        numeric_cols = df_plot.select_dtypes(include=[np.number]).columns.tolist()
        
        nota_cols = []
        for col in numeric_cols:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in ['nota', 'nt_', 'nu_nota', 'media', 'redacao', 'cn', 'ch', 'lc', 'mt']):
                nota_cols.append(col)
        
        if not nota_cols:
            nota_cols = numeric_cols
            st.info(f"Mostrando todas as {len(nota_cols)} colunas numéricas disponíveis.")
        
        st.subheader(f"🎯 Análise das Notas")
        
        if nota_cols:
            selected_notes = st.multiselect(
                "Selecione as colunas para análise:",
                nota_cols,
                default=nota_cols[:min(3, len(nota_cols))] if len(nota_cols) > 0 else []
            )
            
            if selected_notes:
                st.subheader("📊 Estatísticas Descritivas")
                stats_notes = df_plot[selected_notes].describe()
                st.dataframe(stats_notes)
                
                st.subheader("📊 Histogramas de Distribuição")
                for nota in selected_notes:
                    data_clean = df_plot[nota].dropna()
                    if len(data_clean) > 0:
                        st.write(f"**{nota}** - {len(data_clean):,} valores válidos")
                        fig_hist = create_optimized_histogram(data_clean, nota)
                        st.plotly_chart(fig_hist, use_container_width=True)
                
                if len(selected_notes) > 1:
                    st.subheader("📦 Comparação entre Notas")
                    fig_box = go.Figure()
                    for nota in selected_notes:
                        data_clean = df_plot[nota].dropna()
                        if len(data_clean) > 0:
                            fig_box.add_trace(go.Box(
                                y=data_clean,
                                name=nota,
                                boxmean='sd'
                            ))
                    st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.warning("⚠️ Nenhuma coluna numérica encontrada na base de resultados!")
    
    # Página 4: Correlações
    elif page == "🔗 Correlações":
        st.header("🔗 Análise de Correlação")
        
        base_options = ["Participantes", "Resultados"]
        selected_base = st.radio("Selecione a base:", base_options)
        
        if selected_base == "Participantes":
            df_corr = df_participantes_analise
        else:
            df_corr = df_resultados_analise
        
        numeric_cols = df_corr.select_dtypes(include=[np.number]).columns.tolist()
        valid_cols = [col for col in numeric_cols if 'inscricao' not in col.lower() and 'id' not in col.lower()]
        
        if len(valid_cols) < 2:
            valid_cols = numeric_cols
        
        if len(valid_cols) >= 2:
            st.write(f"**{len(valid_cols)} variáveis numéricas disponíveis**")
            
            selected_vars = st.multiselect(
                "Selecione as variáveis para análise de correlação:",
                valid_cols,
                default=valid_cols[:min(4, len(valid_cols))]
            )
            
            if len(selected_vars) >= 2:
                with st.spinner("Calculando correlações..."):
                    if len(df_corr) > 100000:
                        corr_df = df_corr[selected_vars].sample(min(50000, len(df_corr))).dropna()
                        corr_matrix = corr_df.corr()
                    else:
                        corr_df = df_corr[selected_vars].dropna()
                        corr_matrix = corr_df.corr()
                
                st.subheader("🔥 Matriz de Correlação")
                fig_heatmap = px.imshow(
                    corr_matrix,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    title="Matriz de Correlação",
                    zmin=-1, zmax=1
                )
                st.plotly_chart(fig_heatmap, use_container_width=True)
                
                st.subheader("📈 Gráfico de Dispersão")
                col1, col2 = st.columns(2)
                
                with col1:
                    var1 = st.selectbox("Variável X:", selected_vars, key="var1_disp")
                with col2:
                    var2 = st.selectbox("Variável Y:", selected_vars, key="var2_disp")
                
                if var1 and var2:
                    if var1 == var2:
                        st.warning("⚠️ Selecione duas variáveis diferentes para o gráfico de dispersão.")
                    else:
                        scatter_data = df_corr[[var1, var2]].dropna()
                        
                        if len(scatter_data) > 0:
                            if len(scatter_data) > 20000:
                                scatter_data = scatter_data.sample(20000, random_state=42)
                            
                            fig_scatter = px.scatter(
                                scatter_data,
                                x=var1,
                                y=var2,
                                title=f'Dispersão: {var1} vs {var2}',
                                opacity=0.5,
                                trendline="ols",
                                trendline_color_override="red"
                            )
                            
                            fig_scatter.update_layout(
                                xaxis_title=var1,
                                yaxis_title=var2,
                                showlegend=True
                            )
                            
                            st.plotly_chart(fig_scatter, use_container_width=True)
                            
                            corr_value = scatter_data[var1].corr(scatter_data[var2])
                            p_value = stats.pearsonr(scatter_data[var1], scatter_data[var2])[1]
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Correlação de Pearson", f"{corr_value:.4f}")
                            with col2:
                                st.metric("P-valor", f"{p_value:.4f}")
                            
                            if abs(corr_value) > 0.7:
                                st.success("✅ Correlação forte")
                            elif abs(corr_value) > 0.3:
                                st.info("📊 Correlação moderada")
                            else:
                                st.warning("⚠️ Correlação fraca")
                        else:
                            st.warning("Não há dados suficientes para criar o gráfico de dispersão.")
            else:
                st.info("Selecione pelo menos duas variáveis para análise de correlação.")
        else:
            st.warning(f"⚠️ São necessárias pelo menos 2 variáveis numéricas para correlação. Encontradas: {len(valid_cols)}")
    
    # Rodapé
    st.markdown("---")
    st.markdown("**🚀 Versão Otimizada** | Análise ENEM 2024")
    
else:
    st.error("❌ Não foi possível carregar os dados. Verifique os arquivos CSV.")