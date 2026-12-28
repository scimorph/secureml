# SecureML Examples

Every script runs on its own with small, invented data. None of them needs arguments, a server or an account, and they do not write files outside a temporary folder.

```bash
# From the root directory of the project
uv sync                                                       # or: pip install -e .
uv run python examples/anonymization/k_anonymity_basics.py    # or: python examples/...
```

Most examples finish within a minute; the federated and deep learning ones take longest. They stop with an error if a result is not as expected. Optional parts that need something you have not installed, such as TensorFlow, WeasyPrint or `hvac` (`pip install secureml[vault]`), are skipped with a message.

The compliance checks read free text with a spaCy language model, which SecureML downloads the first time if it is missing.

New to SecureML? Start with [`basic_usage.py`](basic_usage.py).

## Anonymization

| Example | What it shows |
|---|---|
| [`anonymization/automatic_detection.py`](anonymization/automatic_detection.py) | What happens if you leave out sensitive_columns, and how to check the automatic choice. |
| [`anonymization/data_masking.py`](anonymization/data_masking.py) | Mask the columns of a customer table for the screens of a support team. |
| [`anonymization/format_preserving_encryption.py`](anonymization/format_preserving_encryption.py) | Replace card and account numbers by other numbers of the same format. |
| [`anonymization/generalization_methods.py`](anonymization/generalization_methods.py) | Make every kind of column coarser with method="generalization". |
| [`anonymization/input_formats.py`](anonymization/input_formats.py) | Anonymize the same table in every input format that anonymize() accepts. |
| [`anonymization/k_anonymity_basics.py`](anonymization/k_anonymity_basics.py) | k-anonymity with the default settings, on an HR table. |
| [`anonymization/k_anonymity_custom_groups.py`](anonymization/k_anonymity_custom_groups.py) | k-anonymity with your own category groups and tuned settings, on a health survey. |
| [`anonymization/k_anonymity_dates_and_missing_values.py`](anonymization/k_anonymity_dates_and_missing_values.py) | k-anonymity on hospital data with dates, time zones, missing values and category columns. |
| [`anonymization/layered_pipeline.py`](anonymization/layered_pipeline.py) | Protect a table in layers: pseudonymize, mask, generalize, then k-anonymize. |
| [`anonymization/linking_pseudonymized_tables.py`](anonymization/linking_pseudonymized_tables.py) | Link two tables after replacing the personal key that they share. |
| [`anonymization/pseudonymization_strategies.py`](anonymization/pseudonymization_strategies.py) | Pseudonymization with hashes, salted hashes, your own mapping and format options. |
| [`anonymization/reidentification_risk.py`](anonymization/reidentification_risk.py) | Attack a table without names, then see how k-anonymity changes the result. |

## Synthetic data

| Example | What it shows |
|---|---|
| [`synthetic/copula_method.py`](synthetic/copula_method.py) | Generate linked columns with the "copula" method and its options. |
| [`synthetic/quality_report.py`](synthetic/quality_report.py) | Compare synthetic data methods on usefulness and on closeness to the real records. |
| [`synthetic/reproducibility_and_types.py`](synthetic/reproducibility_and_types.py) | Get the same synthetic table again, with the same column types, and with more rows. |
| [`synthetic/sdv_copula_constraints.py`](synthetic/sdv_copula_constraints.py) | Synthetic hotel bookings that follow the rules of real ones, with method "sdv-copula". |
| [`synthetic/sdv_deep_models.py`](synthetic/sdv_deep_models.py) | Synthetic customers from deep models: methods "sdv-tvae", "sdv-ctgan" and "gan". |
| [`synthetic/sensitivity_detection.py`](synthetic/sensitivity_detection.py) | Which columns does generate_synthetic_data treat as sensitive, and how do you control it? |
| [`synthetic/simple_method.py`](synthetic/simple_method.py) | Make demo data with the "simple" method, replacing sensitive columns by fake values. |
| [`synthetic/statistical_method.py`](synthetic/statistical_method.py) | Generate synthetic orders with the "statistical" method and its options. |
| [`synthetic/train_synthetic_test_real.py`](synthetic/train_synthetic_test_real.py) | Train on synthetic data, test on real data: is the synthetic table good enough for a model? |

## Training with differential privacy

| Example | What it shows |
|---|---|
| [`privacy/custom_training_setup.py`](privacy/custom_training_setup.py) | Bring your own optimizer, loss and network to differentially private training. |
| [`privacy/dp_classifier.py`](privacy/dp_classifier.py) | Train a tabular classifier with differential privacy and compare it with a normal one. |
| [`privacy/dp_regression.py`](privacy/dp_regression.py) | Train a regression model with differential privacy. |
| [`privacy/epsilon_tradeoff.py`](privacy/epsilon_tradeoff.py) | Measure how accuracy depends on epsilon, averaged over several random seeds. |
| [`privacy/membership_inference.py`](privacy/membership_inference.py) | Can someone with access to a model tell who was in its training data? |
| [`privacy/noise_multiplier_and_clipping.py`](privacy/noise_multiplier_and_clipping.py) | Set the noise and the clipping limit yourself, and work out the epsilon that results. |
| [`privacy/validation_and_early_stopping.py`](privacy/validation_and_early_stopping.py) | Watch private training with a validation split, stop it early, and know what that costs. |

## Federated learning

| Example | What it shows |
|---|---|
| [`federated/basic_training.py`](federated/basic_training.py) | Four small hospitals train one model together without pooling their patient records. |
| [`federated/client_failures.py`](federated/client_failures.py) | Federated training when some, or all, of the clients have bad data. |
| [`federated/grpc_server_and_clients.py`](federated/grpc_server_and_clients.py) | Federated training over a real network connection, with one server and two clients. |
| [`federated/local_epochs_and_saving.py`](federated/local_epochs_and_saving.py) | Tune the local training of a federated model, save the result, and use it later. |
| [`federated/non_iid_clients.py`](federated/non_iid_clients.py) | Federated learning when every client sees a different mix of classes ("non-IID" data). |
| [`federated/private_training.py`](federated/private_training.py) | Federated learning with differential privacy. |
| [`federated/server_side_evaluation.py`](federated/server_side_evaluation.py) | Watch a federated training round by round, and keep the best model. |
| [`federated/weight_update_strategies.py`](federated/weight_update_strategies.py) | See what the weight update options of FederatedConfig really do in a simulation. |

## Compliance checks

| Example | What it shows |
|---|---|
| [`compliance/auditor_dataset_and_model.py`](compliance/auditor_dataset_and_model.py) | Audit a dataset and a model with ComplianceAuditor, and keep a record of every audit. |
| [`compliance/auditor_pipeline.py`](compliance/auditor_pipeline.py) | Audit a whole machine learning pipeline against GDPR and write the result as a PDF. |
| [`compliance/ccpa_check.py`](compliance/ccpa_check.py) | Check a web shop's customer data and model against the CCPA (California). |
| [`compliance/gdpr_check.py`](compliance/gdpr_check.py) | Check a gym's membership table against GDPR, fix what is found, and check again. |
| [`compliance/hipaa_check.py`](compliance/hipaa_check.py) | Check a clinic's visit table against HIPAA before and after Safe Harbor de-identification. |
| [`compliance/lgpd_check.py`](compliance/lgpd_check.py) | Check a Brazilian credit cooperative's loan data against the LGPD, step by step. |
| [`compliance/personal_data_in_text.py`](compliance/personal_data_in_text.py) | Look for personal and health data in free text columns, and see what the search misses. |
| [`compliance/regulation_presets.py`](compliance/regulation_presets.py) | Use the regulation presets as data: compare regulations and plan a model for several markets. |
| [`compliance/release_gate.py`](compliance/release_gate.py) | Block the release of a dataset in a CI pipeline if the compliance check finds problems. |

## Audit trails and reports

| Example | What it shows |
|---|---|
| [`audit/audit_decorator.py`](audit/audit_decorator.py) | Audit functions with the audit_function decorator. |
| [`audit/audit_trail.py`](audit/audit_trail.py) | Keep an audit trail for a small loan-scoring project. |
| [`audit/custom_templates.py`](audit/custom_templates.py) | Write audit reports in the layout of your own organization. |
| [`audit/html_reports.py`](audit/html_reports.py) | Turn a compliance check and an audit trail into HTML reports with charts and a logo. |
| [`audit/pdf_reports.py`](audit/pdf_reports.py) | Write compliance and audit reports as PDF, or as HTML if PDF is not available here. |
| [`audit/searching_logs.py`](audit/searching_logs.py) | Search audit logs by operation, name and time. |

## Encryption keys

| Example | What it shows |
|---|---|
| [`keys/environment_keys.py`](keys/environment_keys.py) | Read encryption keys from environment variables with KeyManager. |
| [`keys/key_derivation.py`](keys/key_derivation.py) | Derive separate keys for separate purposes from one master key. |
| [`keys/key_rotation.py`](keys/key_rotation.py) | Rotate the key behind pseudonyms and see which records can still be linked. |
| [`keys/vault.py`](keys/vault.py) | Keep encryption keys in HashiCorp Vault with KeyManager. |

## Command line

| Example | What it shows |
|---|---|
| [`cli/anonymize_files.py`](cli/anonymize_files.py) | Anonymize CSV, JSON and Parquet files from the command line. |
| [`cli/check_compliance.py`](cli/check_compliance.py) | Check a data set for GDPR and HIPAA problems from the command line. |
| [`cli/generate_synthetic.py`](cli/generate_synthetic.py) | Generate synthetic data from the command line. |
| [`cli/keys.py`](cli/keys.py) | Create and read encryption keys in HashiCorp Vault from the command line. |
| [`cli/presets_and_environment.py`](cli/presets_and_environment.py) | Look at the regulation presets and the isolated environment from the command line. |

## Complete use cases

| Example | What it shows |
|---|---|
| [`use_cases/anonymization_service.py`](use_cases/anonymization_service.py) | A small web service that k-anonymizes patient records, tested without starting a server. |
| [`use_cases/bank_fraud_model.py`](use_cases/bank_fraud_model.py) | Train a fraud model with differential privacy on imbalanced data, and keep an audit trail. |
| [`use_cases/hospital_research_release.py`](use_cases/hospital_research_release.py) | Prepare patient records for a research group outside the hospital. |
| [`use_cases/hr_salary_survey.py`](use_cases/hr_salary_survey.py) | Release the answers of an internal salary survey so that they stay useful. |
| [`use_cases/marketing_ccpa_requests.py`](use_cases/marketing_ccpa_requests.py) | Answer CCPA access, deletion and opt-out requests, and document in an audit trail that it was done. |
| [`use_cases/multi_country_company.py`](use_cases/multi_country_company.py) | One customer table, three laws: check it against GDPR, LGPD and CCPA and write one report. |
| [`use_cases/polars_batch_job.py`](use_cases/polars_batch_job.py) | Anonymize a folder of files with Polars, and keep going when some files are broken. |
| [`use_cases/test_data_for_developers.py`](use_cases/test_data_for_developers.py) | Fill a development database with two related synthetic tables. |

## Overviews in one file

| Example | What it shows |
|---|---|
| [`anonymization_examples.py`](anonymization_examples.py) | The four anonymization methods of SecureML on one small table of invented people. |
| [`api_server.py`](api_server.py) | A FastAPI server with endpoints for anonymization, synthetic data and compliance checks. |
| [`audit_trail_examples.py`](audit_trail_examples.py) | Audit trails for a small credit scoring project, in four steps. |
| [`basic_usage.py`](basic_usage.py) | The main features of SecureML in one short script. |
| [`compliance_checking.py`](compliance_checking.py) | The same patient records checked against several regulation presets. |
| [`compliance_examples.py`](compliance_examples.py) | Check a dataset, a model and a whole pipeline against GDPR, and write a PDF report. |
| [`differential_privacy_examples.py`](differential_privacy_examples.py) | Four differential privacy examples in one script. |
| [`federated_learning_examples.py`](federated_learning_examples.py) | Federated learning examples: PyTorch, TensorFlow, differential privacy, weight update strategies, and the code for a real server with clients. |
| [`report_generation_examples.py`](report_generation_examples.py) | HTML reports from compliance checks and audit trails, in six examples. |
| [`synthetic_data_examples.py`](synthetic_data_examples.py) | All synthetic data methods of SecureML on one table of invented loan applicants. |
| [`using_vault.py`](using_vault.py) | Use encryption keys from a HashiCorp Vault server. |
| [`cli_examples.sh`](cli_examples.sh) | The `secureml` commands in a Bash script. Takes a few minutes. |

## API server

`api_server.py` sends itself a few test requests and stops. To keep the server running, install FastAPI and Uvicorn and use `--serve`:

```bash
pip install fastapi uvicorn
python examples/api_server.py --serve --port 8000
```

Then open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive API documentation.
