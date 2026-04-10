# Building an Intelligent Application - Final Project

This project implements the **easiest valid track from the assignment**:  
**Track 1: Natural Language Processing (NLP)**.

## Project Idea

An intelligent **course assistant chatbot** that performs intent detection for student questions
such as greetings, schedule requests, course info, assignment deadline inquiries, and support contact.

The model is implemented in **PyTorch** and trained with gradient descent + backpropagation.

## Structure

- `data/intents.json` - dataset of intents, patterns, and responses
- `src/train.py` - training + evaluation script
- `src/chat.py` - interactive CLI demo app
- `src/model.py` - neural model definition
- `src/utils.py` - preprocessing and data helpers
- `results/` - saved model artifacts and metrics
- `report/Final_Report.md` - comprehensive report (ready to export to PDF)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python src/train.py
```

This creates:
- `results/model.pt`
- `results/model_meta.json`
- `results/metrics.json`

## Run the Application

```bash
python src/chat.py
```

Type `quit` to exit.

## Submission Checklist

- [x] Working NLP application
- [x] Model training and evaluation metrics
- [x] Comprehensive report file (`report/Final_Report.md`)
- [ ] Export report to PDF for final upload
- [ ] 2-minute demo video link

## Export Report to PDF

Use the PowerShell helper script:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/export_report.ps1
```

If you do not have Pandoc installed, install it from [pandoc.org](https://pandoc.org/installing.html), then run the command again.
