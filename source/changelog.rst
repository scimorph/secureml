Changelog
=========

0.4.1
-----

This release fixes bugs found while writing 68 new example scripts. Some fixes prevent real
sensitive values from appearing in the output, so we recommend that all users upgrade.

Check before upgrading
^^^^^^^^^^^^^^^^^^^^^^

- **Pseudonyms can change.** Format-preserving pseudonyms of long numbers, and results with
  ``preserve_format=False``, differ from 0.4.0. Tables pseudonymized with different versions may
  no longer link.
- **Synthetic data changes.** The same ``seed`` can give different data than in 0.4.0.
- **Unknown sensitive columns are now an error** in ``generate_synthetic_data``,
  ``secureml synthetic generate`` and ``secureml anonymization k-anonymize``.
- **A model with one output now needs a suitable loss.** With the default ``CrossEntropyLoss``,
  PyTorch training raises an error instead of learning nothing. Use ``BCEWithLogitsLoss``,
  ``BCELoss`` or ``MSELoss``.
- **Unusable keys are now an error.** This covers empty secrets, derived keys over 32 bytes, and
  keys over 32 bytes whose secret has another length.
- **Failed** ``secureml keys`` **and** ``presets show`` **commands now return a non-zero exit
  code.** Scripts that ignored these failures may now stop.
- **Compliance checks can report more findings** for the same data.

Privacy fixes
^^^^^^^^^^^^^

- The ``simple`` synthetic method no longer copies real values of sensitive columns for which it
  has no specific generator.
- The ``statistical`` method and SecureML's own ``copula`` method no longer copy real numbers and
  dates in cases where they should generate new ones.
- ``preserve_format=False`` no longer keeps parts of the original value.
- Built-in masks now also mask values that do not match the expected pattern, such as an SSN
  without hyphens.

Added
^^^^^

- ``ComplianceReport.to_dict()``.
- ``--length`` option for ``secureml keys get-key``.
- ``anonymize`` accepts ``pathlib.Path`` objects.
- ``secureml compliance check`` prints warnings as well as issues.
- 68 example scripts, with an overview in ``examples/README.md``.

Fixed
^^^^^

**Anonymization**

- Format-preserving pseudonyms of long numbers, such as card numbers, are digits instead of X's.
- Generalization handles dates with time zones, fractional steps, and constant or empty columns.
- The ``quantile`` binning strategy makes groups of similar size. It was treated as
  ``equal_width``.
- NumPy arrays that mix text and numbers keep their numeric columns, and PyArrow results no longer
  get an extra index column.

**Synthetic data**

- ``statistical`` keeps the strength of correlations between numeric columns and the range of
  dates, and accepts missing dates.
- ``seed`` also covers generated fake values and the SDV deep learning models.
- Unique constraints hold for the whole result. If there are not enough different values, you get
  fewer rows and a warning.
- Schema templates return values of the requested types.
- The documented ``copula`` and ``gan`` options work when SDV is installed.
- Ordered categories, nullable types and dates without a time are preserved.

**Private and federated training**

- Training with class losses such as ``CrossEntropyLoss`` works with
  ``differentially_private_train``.
- Models with BatchNorm can learn from table data.
- Federated training supports regression and binary models with one output.
- Reported accuracy is correct for binary models, and is no longer printed for regression.

**Compliance**

- The GDPR, HIPAA and LGPD checks recognize more column names, including names without accents.
- HIPAA checks find email addresses, phone numbers and SSNs in text. Personal data checks find
  Brazilian CPF numbers.
- Columns such as ``message`` and ``description`` are no longer mistaken for identifiers because
  they contain "age" or "ip".
- Model audits no longer include results for an empty dataset.

**Audit logs and reports**

- Log searches no longer drop entries containing " - " or mix up operations with similar names.
  Time filters accept all ISO formats.
- NumPy values can be logged.
- Default report templates ship with the package instead of being written into it at run time.
- Creating a PDF no longer overwrites and deletes an HTML report of the same name.
- Custom CSS is no longer escaped, and charts work without a display.

**Command line**

- ``anonymization k-anonymize`` and ``compliance check --output`` no longer crash.
- ``keys configure-vault`` no longer claims to save the settings.
- Preset, metadata and model configuration files are read as UTF-8 on every platform.

Documentation
^^^^^^^^^^^^^

- The k-anonymity example no longer leaves names, emails and SSNs readable, and the private
  training example no longer uses softmax.
- Format-preserving pseudonymization is no longer described as FF3-1. It is a simplified
  construction and cannot be decrypted.
