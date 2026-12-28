#!/bin/bash
# SecureML CLI examples: runs the commands of the secureml command-line interface.
#
#   bash examples/cli_examples.sh
#
# It works in a temporary folder and deletes it at the end. It takes a few minutes, because every
# command starts Python and loads the library again. Commands that need something that is not
# there (Vault, SDV or TensorFlow, WeasyPrint, a spaCy model) are shown, but skipped with a message.
# The people in the sample data are invented.

set -euo pipefail

# Set up colors for better readability, but not in log files
if [ -t 1 ]; then GREEN='\033[0;32m'; BLUE='\033[0;34m'; NC='\033[0m'; else GREEN=''; BLUE=''; NC=''; fi

print_header() {
    echo -e "\n${BLUE}=============================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}=============================================${NC}\n"
}

# Print a command, then run it. The script stops if it fails.
run_command() {
    echo -e "${GREEN}\$ $1${NC}"
    eval "$1"
    echo ""
}

# Print a command that is not run, and why
show_command() {
    echo -e "${GREEN}\$ $1${NC}"
    echo -e "(not run: $2)\n"
}

fail() {
    echo "ERROR: $1" >&2
    exit 1
}

# Use secureml from the .venv folder of this repository, or else from the active environment.
# Another version that is installed elsewhere may not have the same commands and fixes.
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$repo/.venv/bin:$repo/.venv/Scripts:$PATH"
command -v secureml > /dev/null || fail "secureml not found. Activate its environment or run: pip install secureml"
environment="$(dirname "$(command -v secureml)")"
has_module() {
    PATH="$environment:$PATH" python -c \
        "import importlib.util, sys; sys.exit(importlib.util.find_spec('$1') is None)" 2> /dev/null
}

work="$(mktemp -d)"
trap 'cd /; rm -rf "$work"' EXIT
cd "$work"

print_header "Basic Help Commands"
run_command "secureml --help"
run_command "secureml --version"
run_command "secureml anonymization --help"

# ---------------------------------------------
print_header "1. Anonymization Examples"

echo "# First, let's create a sample dataset with 300 invented patients"
awk 'BEGIN {
    split("12345 23456 34567", zip, " ")
    split("Hypertension Diabetes Asthma Migraine Allergies Anxiety", diagnosis, " ")
    print "id,name,age,zipcode,income,diagnosis,email"
    x = 42
    for (i = 1; i <= 300; i++) {
        x = (x * 16807) % 2147483647; age = 25 + x % 40
        x = (x * 16807) % 2147483647; z = zip[1 + x % 3]
        x = (x * 16807) % 2147483647; income = 50000 + 500 * (x % 150)
        x = (x * 16807) % 2147483647; d = diagnosis[1 + x % 6]
        printf "%d,Patient %d,%d,%s,%d,%s,patient%d@example.com\n", i, i, age, z, income, d, i
    }
}' > sample_data.csv
run_command "head -n 4 sample_data.csv"

# k-anonymize copies columns that are neither --quasi-id nor --sensitive without changes.
# Columns that identify a person on their own (id, name, email) must be removed first.
run_command "cut -d, -f3-6 sample_data.csv > without_names.csv"

# Basic k-anonymity: every combination of age and zipcode is shared by at least 3 people.
# --sensitive columns stay as they are.
run_command "secureml anonymization k-anonymize without_names.csv anonymized_data.csv \
--quasi-id age --quasi-id zipcode \
--sensitive diagnosis --sensitive income \
--k 3"
run_command "head -n 4 anonymized_data.csv"
smallest="$(tr -d '\r' < anonymized_data.csv | awk -F, 'NR > 1 { n[$1 "," $2]++ }
    END { m = NR; for (g in n) if (n[g] < m) m = n[g]; print m }')"
echo -e "Smallest group with the same age and zipcode: $smallest people\n"
[ "$smallest" -ge 3 ] || fail "a group has fewer than 3 people"

# Specify the output format. The extension of the output file does not select it.
# Without --quasi-id, all columns that are not sensitive are treated as quasi-identifiers.
run_command "secureml anonymization k-anonymize without_names.csv anonymized_data.json \
--sensitive diagnosis --sensitive income \
--k 5 \
--format json"

# ---------------------------------------------
print_header "2. Compliance Checking Examples"

# The metadata and the model configuration are your own statements: the checks trust them.
cat << 'EOF' > metadata.json
{
    "description": "Patient health data",
    "data_owner": "Example Hospital",
    "data_retention_period": "5 years",
    "data_encrypted": true,
    "data_storage_location": "EU",
    "contains_ca_residents": true,
    "consent_obtained": true,
    "consent_date": "2023-01-15"
}
EOF
cat << 'EOF' > model_config.json
{
    "model_type": "RandomForestClassifier",
    "parameters": {
        "n_estimators": 100,
        "max_depth": 5
    },
    "supports_forget_request": true,
    "supports_deletion_request": true,
    "data_processing_purpose": "Medical diagnosis prediction",
    "model_storage_location": "EU"
}
EOF
echo -e "metadata.json and model_config.json created.\n"

# Without this language model, the command would download and install it
check_compliance() {
    if has_module en_core_web_sm; then
        run_command "secureml compliance check $1"
    else
        show_command "secureml compliance check $1" "first run python -m spacy download en_core_web_sm"
    fi
}

# Basic compliance check, with a summary on the screen
check_compliance "sample_data.csv --regulation GDPR"

# Compliance check with metadata
check_compliance "sample_data.csv \
--regulation GDPR \
--metadata metadata.json \
--output gdpr_report.html \
--format html"

# Compliance check with a model configuration. PDF needs WeasyPrint and its system libraries.
if PATH="$environment:$PATH" python -c "import weasyprint" > /dev/null 2>&1; then
    check_compliance "sample_data.csv \
--regulation HIPAA \
--metadata metadata.json \
--model-config model_config.json \
--output hipaa_report.pdf \
--format pdf"
else
    show_command "secureml compliance check sample_data.csv --regulation HIPAA --metadata metadata.json \
--model-config model_config.json --output hipaa_report.pdf --format pdf" "WeasyPrint does not work here"
fi

# ---------------------------------------------
print_header "3. Synthetic Data Generation Examples"

# Naming the sensitive columns is the safest way: they get invented values. Text columns
# that are not sensitive are filled with values from the original data.
run_command "secureml synthetic generate sample_data.csv synthetic_data.csv \
--method statistical \
--sensitive name --sensitive email \
--samples 100"
run_command "head -n 4 synthetic_data.csv"
if cut -d, -f7 sample_data.csv | tail -n +2 | grep -qFf - synthetic_data.csv; then
    fail "a real e-mail address is in the synthetic data"
fi

# Automatic detection of sensitive columns. Check the list that it prints: a text column that is
# missing from it keeps real values. With this high confidence threshold, "name" is not detected,
# so synthetic_data2.csv is not fit for sharing.
run_command "secureml synthetic generate sample_data.csv synthetic_data2.csv \
--method statistical \
--auto-detect-sensitive \
--sensitivity-confidence 0.7 \
--samples 150"

# The GAN method uses SDV, or TensorFlow if SDV is not installed. Real use needs far more epochs.
gan="secureml synthetic generate sample_data.csv synthetic_data3.parquet \
--method gan \
--sensitive name --sensitive email --sensitive diagnosis \
--epochs 20 --batch-size 16 \
--samples 200 \
--format parquet"
if has_module sdv || has_module tensorflow; then
    run_command "$gan"
else
    show_command "$gan" "neither SDV nor TensorFlow is installed"
fi

# ---------------------------------------------
print_header "4. Regulation Presets Examples"

# List available presets
run_command "secureml presets list"

# Show the GDPR preset (only the beginning, as it is long)
run_command "secureml presets show gdpr > gdpr_preset.json; head -n 12 gdpr_preset.json"

# Extract a specific field from a preset
run_command "secureml presets show gdpr --field personal_data_identifiers"

# Save a preset to a file
run_command "secureml presets show hipaa --output hipaa_preset.json"
[ -s hipaa_preset.json ] || fail "hipaa_preset.json was not written"

# ---------------------------------------------
print_header "5. Isolated Environment Examples"

# Set up a separate environment for TensorFlow Privacy
show_command "secureml environments setup-tf-privacy" "it downloads and installs TensorFlow"

# Get environment info
run_command "secureml environments info"

# ---------------------------------------------
print_header "6. Key Management Examples"

# These commands need a HashiCorp Vault server. Pass the token in an environment variable:
# with --vault-token, it would end up in the shell history and the list of processes.
keys=(
    "secureml keys configure-vault --vault-path secureml --test-connection"
    "secureml keys generate-key --key-name patient_data_key --length 32 --encoding hex"
    "secureml keys get-key --key-name patient_data_key --encoding base64"
)
echo -e "# The first command only tests the connection. The last one prints the key on the screen.\n"
for command in "${keys[@]}"; do
    show_command "$command" "set SECUREML_VAULT_URL and SECUREML_VAULT_TOKEN and run it yourself"
done

# ---------------------------------------------
print_header "7. End-to-End Example Workflow"

echo "# 1. Check the original dataset"
check_compliance "sample_data.csv --regulation GDPR --output compliance_original.json"
echo "# 2. Remove direct identifiers and make the rest k-anonymous"
run_command "cut -d, -f3-6 sample_data.csv > prepared.csv"
run_command "secureml anonymization k-anonymize prepared.csv anonymized_for_processing.csv \
--quasi-id age --quasi-id zipcode --sensitive diagnosis --sensitive income --k 3"
echo "# 3. Check the anonymized dataset"
check_compliance "anonymized_for_processing.csv --regulation GDPR --metadata metadata.json \
--output compliance_anonymized.json"
echo "# 4. Generate synthetic data from it for researchers"
run_command "secureml synthetic generate anonymized_for_processing.csv synthetic_for_sharing.csv \
--method statistical --samples 200"
echo "# 5. Check the synthetic data"
check_compliance "synthetic_for_sharing.csv --regulation GDPR --metadata metadata.json \
--output compliance_synthetic.json"
if [ -f compliance_original.json ]; then
    run_command "grep issues_count compliance_original.json compliance_anonymized.json compliance_synthetic.json"
fi

echo "A check without issues means that these heuristics found nothing. It does not prove that the"
echo "data is anonymous or that its use is legal. Rare or extreme values can still point to people."
echo -e "\nAll examples completed."
