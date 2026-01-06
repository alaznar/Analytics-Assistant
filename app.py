import io
import os
import textwrap
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from src.eda import build_dataset_profile, quick_eda_tables
from src.charts import auto_charts
from src.llm import ask_llm_for_pandas
from src.sandbox import run_user_code_safely, SandboxError


st.set_page_config(page_title="Smart Data Assistant", layout="wide")

st.title("🧠 Smart Data Assistant")
st.caption("Sube un CSV, mira EDA y gráficos, y pregunta en lenguaje natural (con IA).")


def read_csv_bytes(
    data: bytes,
    sep: str,
    encoding: str,
    decimal: str,
) -> pd.DataFrame:
    bio = io.BytesIO(data)
    return pd.read_csv(bio, sep=sep, encoding=encoding, decimal=decimal)


def infer_sep(name: str) -> str:
    if name.lower().endswith(".tsv"):
        return "\t"
    return ","


with st.sidebar:
    st.header("⚙️ Carga de datos")
    uploaded = st.file_uploader("Sube un CSV / TSV", type=["csv", "tsv"])
    sep = st.text_input("Separador", value="," if not uploaded else infer_sep(uploaded.name))
    encoding = st.text_input("Encoding", value="utf-8")
    decimal = st.text_input("Decimal", value=".")
    st.divider()

    st.header("🤖 Config IA")
    default_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    model = st.text_input("Modelo (OPENAI_MODEL)", value=default_model)
    st.caption("En Streamlit Cloud usa Secrets. En local usa .env")
    st.divider()

    st.header("🧪 Opciones")
    max_sample_rows = st.slider("Filas de ejemplo para el perfil", 3, 20, 8)
    max_categories = st.slider("Top categorías en perfil/gráficos", 5, 30, 15)
    st.divider()

    st.header("🛡️ Seguridad")
    st.caption("El código generado por IA se ejecuta con restricciones (AST).")


if "df" not in st.session_state:
    st.session_state.df = None
if "profile" not in st.session_state:
    st.session_state.profile = None
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []  # list of dicts: {q, plan, code, result_summary}


if uploaded:
    try:
        df = read_csv_bytes(uploaded.getvalue(), sep=sep, encoding=encoding, decimal=decimal)
        st.session_state.df = df
        st.success(f"Dataset cargado: {df.shape[0]:,} filas × {df.shape[1]:,} columnas")
    except Exception as e:
        st.session_state.df = None
        st.error(f"No pude leer el archivo. Error: {e}")

df = st.session_state.df

tabs = st.tabs(["📊 EDA", "📈 Gráficos", "💬 Preguntas (IA)", "🗂️ Historial"])

# -------------------- EDA --------------------
with tabs[0]:
    st.subheader("📊 Análisis Exploratorio (rápido)")

    if df is None:
        st.info("Sube un CSV en la barra lateral para comenzar.")
    else:
        st.write("Vista previa:")
        st.dataframe(df.head(50), use_container_width=True)

        with st.spinner("Construyendo tablas de EDA..."):
            eda = quick_eda_tables(df, max_categories=max_categories)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Tipos y nulos")
            st.dataframe(eda["types_nulls"], use_container_width=True)
        with col2:
            st.markdown("#### Estadísticos numéricos")
            st.dataframe(eda["numeric_desc"], use_container_width=True)

        st.markdown("#### Cardinalidad (categóricas)")
        st.dataframe(eda["categorical_cardinality"], use_container_width=True)

        st.markdown("#### Correlaciones (numéricas)")
        if eda["corr"] is None:
            st.info("No hay suficientes columnas numéricas para correlación.")
        else:
            st.dataframe(eda["corr"], use_container_width=True)

        st.divider()
        st.subheader("🧾 Perfil compacto (para el LLM)")
        if st.button("Generar / refrescar perfil"):
            with st.spinner("Generando perfil compacto..."):
                st.session_state.profile = build_dataset_profile(
                    df,
                    max_sample_rows=max_sample_rows,
                    max_categories=max_categories,
                )
        if st.session_state.profile:
            st.code(st.session_state.profile, language="json")
        else:
            st.info("Pulsa el botón para generar el perfil del dataset.")

# -------------------- Charts --------------------
with tabs[1]:
    st.subheader("📈 Gráficos automáticos")

    if df is None:
        st.info("Sube un CSV para ver gráficos.")
    else:
        st.caption("Se generan gráficos según tipos de columnas (numéricas/categóricas).")
        figs = auto_charts(df, max_categories=max_categories)

        if not figs:
            st.info("No pude generar gráficos con este dataset.")
        else:
            for title, fig in figs:
                st.markdown(f"#### {title}")
                st.pyplot(fig, clear_figure=True)

# -------------------- Q&A --------------------
with tabs[2]:
    st.subheader("💬 Pregunta al dataset (IA)")

    if df is None:
        st.info("Sube un CSV para poder preguntar.")
    else:
        if st.session_state.profile is None:
            st.warning("Recomendación: genera el perfil compacto en la pestaña EDA (mejor respuestas y más barato).")

        q = st.text_area(
            "Escribe una pregunta",
            placeholder="Ej: ¿Qué variables están más correlacionadas con 'ventas'? ¿Hay outliers? Haz un análisis por 'segmento'.",
            height=110,
        )

        colA, colB, colC = st.columns([1, 1, 2])
        with colA:
            do_plot = st.checkbox("Permitir gráficos", value=True)
        with colB:
            return_df = st.checkbox("Devolver tabla (df_result)", value=True)
        with colC:
            st.caption("Consejo: preguntas específicas funcionan mejor (columna objetivo, segmento, periodo…).")

        ask = st.button("Preguntar", type="primary", disabled=not bool(q.strip()))

        if ask:
            profile = st.session_state.profile
            if profile is None:
                with st.spinner("Generando perfil mínimo (rápido)..."):
                    profile = build_dataset_profile(df, max_sample_rows=max_sample_rows, max_categories=max_categories)
                    st.session_state.profile = profile

            with st.spinner("Consultando al modelo..."):
                llm_out = ask_llm_for_pandas(
                    question=q.strip(),
                    dataset_profile_json=profile,
                    model=model,
                    allow_plot=do_plot,
                    want_df_result=return_df,
                )

            st.markdown("### 🧠 Plan")
            st.write(llm_out.plan)

            st.markdown("### 🧩 Código (generado)")
            st.code(llm_out.code, language="python")

            st.markdown("### ✅ Ejecución")
            try:
                result = run_user_code_safely(df=df, code=llm_out.code)
                # Mostrar outputs
                if result.stdout:
                    st.markdown("**Salida:**")
                    st.code(result.stdout)

                if isinstance(result.value, (pd.DataFrame, pd.Series)):
                    st.markdown("**Resultado:**")
                    st.dataframe(result.value if isinstance(result.value, pd.DataFrame) else result.value.to_frame(), use_container_width=True)
                elif result.value is not None:
                    st.markdown("**Resultado:**")
                    st.write(result.value)

                # Figuras
                if result.figures:
                    st.markdown("### 📈 Gráficos")
                    for fig in result.figures:
                        st.pyplot(fig, clear_figure=True)

                st.markdown("### 🗣️ Explicación")
                st.write(llm_out.explanation)

                st.session_state.qa_history.append(
                    {
                        "q": q.strip(),
                        "plan": llm_out.plan,
                        "code": llm_out.code,
                        "explanation": llm_out.explanation,
                    }
                )

            except SandboxError as se:
                st.error(f"Bloqueado por seguridad: {se}")
            except Exception as e:
                st.error(f"Error ejecutando el código: {e}")

# -------------------- History --------------------
with tabs[3]:
    st.subheader("🗂️ Historial de preguntas")

    hist = st.session_state.qa_history
    if not hist:
        st.info("Aún no hay preguntas.")
    else:
        for i, item in enumerate(reversed(hist), start=1):
            with st.expander(f"#{len(hist)-i+1} — {item['q']}", expanded=False):
                st.markdown("**Plan**")
                st.write(item["plan"])
                st.markdown("**Código**")
                st.code(item["code"], language="python")
                st.markdown("**Explicación**")
                st.write(item["explanation"])
