import requests
import streamlit as st

API_URL = "http://127.0.0.1:8001"

st.set_page_config(
    page_title="Adult Income Prediction",
    page_icon="💼",
    layout="centered",
)

st.title("💼 Adult Income Prediction")
st.write("Remplissez les informations pour estimer la catégorie de revenu.")

# Vérification de l'état de l'API
with st.sidebar:
    st.header("État de l'API")

    try:
        response = requests.get(f"{API_URL}/docs", timeout=3)
        if response.status_code == 200:
            st.success("API connectée")
        else:
            st.error(f"API indisponible : HTTP {response.status_code}")
    except requests.exceptions.RequestException:
        st.error("API non joignable. Vérifiez que FastAPI est démarrée.")

# Formulaire de prédiction
with st.form("prediction_form"):
    st.subheader("Informations personnelles")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Âge", min_value=1, max_value=100, value=39)

        workclass = st.selectbox(
            "Classe de travail",
            [
                "Private",
                "Self-emp-not-inc",
                "Self-emp-inc",
                "Federal-gov",
                "Local-gov",
                "State-gov",
                "Without-pay",
                "Never-worked",
            ],
        )

        education_num = st.number_input(
            "Niveau d'éducation (education_num)",
            min_value=1,
            max_value=16,
            value=13,
        )

        marital_status = st.selectbox(
            "Situation matrimoniale",
            [
                "Married-civ-spouse",
                "Divorced",
                "Never-married",
                "Separated",
                "Widowed",
                "Married-spouse-absent",
                "Married-AF-spouse",
            ],
        )

        occupation = st.selectbox(
            "Profession",
            [
                "Tech-support",
                "Craft-repair",
                "Other-service",
                "Sales",
                "Exec-managerial",
                "Prof-specialty",
                "Handlers-cleaners",
                "Machine-op-inspct",
                "Adm-clerical",
                "Farming-fishing",
                "Transport-moving",
                "Priv-house-serv",
                "Protective-serv",
                "Armed-Forces",
            ],
        )

        relationship = st.selectbox(
            "Relation familiale",
            [
                "Wife",
                "Own-child",
                "Husband",
                "Not-in-family",
                "Other-relative",
                "Unmarried",
            ],
        )

    with col2:
        race = st.selectbox(
            "Origine (race)",
            [
                "White",
                "Black",
                "Asian-Pac-Islander",
                "Amer-Indian-Eskimo",
                "Other",
            ],
        )

        sex = st.selectbox("Sexe", ["Male", "Female"])

        capital_gain = st.number_input(
            "Gain en capital",
            min_value=0.0,
            value=2174.0,
            step=100.0,
        )

        capital_loss = st.number_input(
            "Perte en capital",
            min_value=0.0,
            value=0.0,
            step=100.0,
        )

        hours_per_week = st.number_input(
            "Heures de travail par semaine",
            min_value=1.0,
            max_value=100.0,
            value=40.0,
            step=1.0,
        )

    submitted = st.form_submit_button(
        "Prédire le revenu",
        use_container_width=True,
    )

# Envoi des données à FastAPI
if submitted:
    payload = {
        "age": age,
        "workclass": workclass,
        "education_num": education_num,
        "marital_status": marital_status,
        "occupation": occupation,
        "relationship": relationship,
        "race": race,
        "sex": sex,
        "capital_gain": capital_gain,
        "capital_loss": capital_loss,
        "hours_per_week": hours_per_week,
    }

    try:
        with st.spinner("Prédiction en cours..."):
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=10,
            )

        if response.status_code == 422:
            st.error("Données invalides : vérifiez les valeurs saisies.")
        elif response.status_code == 500:
            st.error("Erreur interne du serveur FastAPI.")
        else:
            response.raise_for_status()
            result = response.json()

            st.success("Prédiction terminée !")
            st.metric("Revenu prédit", result["income"])
            st.write("Classe prédite :", result["prediction"])

    except requests.exceptions.ConnectionError:
        st.error("Impossible de joindre FastAPI. Vérifiez que l'API fonctionne.")
    except requests.exceptions.Timeout:
        st.error("L'API n'a pas répondu dans le délai imparti.")
    except requests.exceptions.HTTPError:
        st.error(f"Erreur HTTP : {response.status_code}")
    except (ValueError, KeyError):
        st.error("La réponse reçue depuis l'API est invalide.")
    except requests.exceptions.RequestException:
        st.error("Erreur de communication avec l'API.")
