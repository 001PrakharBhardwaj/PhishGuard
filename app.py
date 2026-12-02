
import re
import ipaddress
import joblib
import pandas as pd
import streamlit as st

from urllib.parse import urlsplit
from pathlib import Path


# -------------------- Configuration --------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "phishguard_rf.pkl"
FEATURES_PATH = BASE_DIR / "model" / "url_features.pkl"


# -------------------- Load Model --------------------

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    return model, feature_names


# -------------------- Feature Extraction --------------------

def extract_url_features(raw_url):
    raw_url = str(raw_url).strip()
    candidate = (
        raw_url if "://" in raw_url
        else "//" + raw_url
    )

    try:
        parsed = urlsplit(candidate)
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        raise ValueError("The URL format is invalid.")

    if not host:
        raise ValueError(
            "Could not identify a domain in this URL."
        )

    url_length = len(raw_url)
    domain_length = len(host)

    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0

    labels = host.split(".")
    tld = labels[-1] if len(labels) >= 2 else ""
    subdomains = max(0, len(labels) - 2)

    encoded_count = len(
        re.findall(r"%[0-9a-fA-F]{2}", raw_url)
    )

    letters = sum(c.isalpha() for c in raw_url)
    digits = sum(c.isdigit() for c in raw_url)
    special_chars = sum(
        not c.isalnum() for c in raw_url
    )

    return {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_ip,
        "TLDLength": len(tld),
        "NoOfSubDomain": subdomains,
        "HasObfuscation": int(
            encoded_count > 0 or "@" in raw_url
        ),
        "NoOfObfuscatedChar": encoded_count,
        "ObfuscationRatio": (
            encoded_count / max(url_length, 1)
        ),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": (
            letters / max(url_length, 1)
        ),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": (
            digits / max(url_length, 1)
        ),
        "NoOfEqualsInURL": raw_url.count("="),
        "NoOfQMarkInURL": raw_url.count("?"),
        "NoOfAmpersandInURL": raw_url.count("&"),
        "NoOfOtherSpecialCharsInURL": special_chars,
        "IsHTTPS": int(
            parsed.scheme.lower() == "https"
        )
    }


# -------------------- Page Design --------------------

st.set_page_config(
    page_title="PhishGuard | URL Detector",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ PhishGuard")
st.subheader("Phishing URL Detection")
st.write(
    "Enter a website URL to estimate whether it "
    "resembles a phishing URL."
)

st.info(
    "PhishGuard analyses URL characteristics only. "
    "It does not verify the website's live content."
)


# -------------------- URL Input --------------------

url_input = st.text_input(
    "Website URL",
    placeholder="https://example.com/login"
)

check_url = st.button(
    "Check URL",
    type="primary",
    use_container_width=True
)


# -------------------- Prediction --------------------

if check_url:
    if not url_input.strip():
        st.warning("Please enter a URL.")

    else:
        raw_url = url_input.strip()

        # Add a scheme for parsing if the user omitted it.
        candidate = (
            raw_url if "://" in raw_url
            else "https://" + raw_url
        )

        try:
            parsed_input = urlsplit(candidate)

            if (
                parsed_input.scheme.lower()
                not in {"http", "https"}
                or not parsed_input.hostname
                or "." not in parsed_input.hostname
            ):
                raise ValueError(
                    "Enter a valid URL with a domain, "
                    "such as https://example.com"
                )

            # Extract features using the training definitions.
            features = extract_url_features(raw_url)

            model, feature_names = load_model()

            input_df = pd.DataFrame(
                [[features[name] for name in feature_names]],
                columns=feature_names
            )

            prediction = int(model.predict(input_df)[0])
            probabilities = model.predict_proba(input_df)[0]

            # Assumes the training labels are 0=legitimate,
            # 1=phishing.
            classes = list(model.classes_)
            phishing_index = classes.index(1)
            phishing_probability = float(
                probabilities[phishing_index]
            )

            st.divider()

            if prediction == 1:
                st.error("⚠️ Potential Phishing URL")
                st.write(
                    "The model classifies this URL as "
                    "phishing. Avoid entering sensitive "
                    "information unless you verify the site."
                )
            else:
                st.success("✅ Likely Legitimate URL")
                st.write(
                    "The model classifies this URL as "
                    "legitimate. This is not a guarantee "
                    "that the website is safe."
                )

            st.metric(
                "Model-estimated phishing probability",
                f"{phishing_probability:.2%}"
            )

            st.caption(
                "This score is a model estimate, not a "
                "verified probability of malicious activity."
            )

            with st.expander("View extracted URL features"):
                st.dataframe(
                    input_df.T.rename(
                        columns={0: "Value"}
                    ),
                    use_container_width=True
                )

        except FileNotFoundError:
            st.error(
                "Model files were not found. Check that "
                "both saved files are inside the model folder."
            )

        except (ValueError, KeyError) as error:
            st.error(str(error))
