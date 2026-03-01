# Contributing to OpenPitch ⚽

Thank you for your interest in contributing to OpenPitch! We welcome contributions from developers, football coaches, data scientists, and enthusiasts.

## 🚀 Getting Started

### 1. Fork and Clone

```bash
git clone https://github.com/YOUR_USERNAME/openpitch.git
cd openpitch
```

### 2. Set Up Development Environment

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -e ".[all]"
pre-commit install
```

### 3. Run Tests

```bash
pytest
```

## 📋 How to Contribute

### 🐛 Bug Reports
- Use the [Bug Report](https://github.com/YOUR_USERNAME/openpitch/issues/new?template=bug_report.md) template
- Include your OS, Python version, GPU info, and steps to reproduce

### 💡 Feature Requests
- Use the [Feature Request](https://github.com/YOUR_USERNAME/openpitch/issues/new?template=feature_request.md) template
- Describe the use case and expected behavior

### 💻 Code Contributions
1. Create a feature branch: `git checkout -b feature/my-feature`
2. Make your changes with tests
3. Run linting: `ruff check .`
4. Run tests: `pytest`
5. Submit a Pull Request

### 📊 Dataset Contributions
- Share anonymized tracking data from local matches
- Contribute labeled images for model training
- See `docs/dataset_format.md` for the expected format

### 🌍 Translations
- Help translate the dashboard and reports to other languages
- See `openpitch/dashboard/locales/` for translation files

## 📐 Code Style

- We use **Ruff** for linting and formatting
- Follow PEP 8 conventions
- Add type hints to all public functions
- Write docstrings for all public classes and methods

## 🧪 Testing

- Write tests for all new features
- Maintain >80% code coverage
- Use `pytest` fixtures for common test data

## 📜 License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

**Questions?** Open a [Discussion](https://github.com/YOUR_USERNAME/openpitch/discussions) or reach out on Discord.
