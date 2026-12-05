# make_space_folder.ps1
# Builds a clean folder (next to your project) with everything the Hugging Face Space needs.
# Run from the project root:
#   powershell -ExecutionPolicy Bypass -File deploy\make_space_folder.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path (Split-Path -Parent $root) "ticketflow-space"

if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force "$out\app", "$out\src", "$out\results", "$out\.streamlit" | Out-Null

function Write-Unix($path, $text) {
    # UTF-8 without BOM and Unix line endings (Docker and YAML prefer this)
    $clean = ($text -replace "`r`n", "`n") + "`n"
    [System.IO.File]::WriteAllText($path, $clean, (New-Object System.Text.UTF8Encoding($false)))
}

$dockerfile = @'
FROM python:3.13-slim

# Hugging Face Spaces runs the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# download the NLTK sentiment lexicon and the model once, while the image is built
RUN python -c "import nltk; nltk.download('vader_lexicon')"
RUN python -c "from transformers import AutoModelForSequenceClassification, AutoTokenizer; m='trishurao/support-ticket-classifier'; AutoTokenizer.from_pretrained(m); AutoModelForSequenceClassification.from_pretrained(m)"

COPY --chown=user . .

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
'@

$requirements = @'
--extra-index-url https://download.pytorch.org/whl/cpu
torch
transformers
nltk
pandas
altair
streamlit
'@

$readme = @'
---
title: TicketFlow Support Ticket Router
colorFrom: purple
colorTo: pink
sdk: docker
app_port: 8501
pinned: false
short_description: AI triage and routing for customer support tickets
tags:
  - streamlit
---

# TicketFlow: Support Ticket Router

Classifies customer support tickets with a fine-tuned DistilBERT model (Banking77), estimates urgency and
sentiment, and routes each ticket to a team, or to a human when the model is not confident.

Source code: https://github.com/Tamanna-Rao/support-ticket-router
'@

Write-Unix "$out\Dockerfile" $dockerfile
Write-Unix "$out\requirements.txt" $requirements
Write-Unix "$out\README.md" $readme

Copy-Item "$root\app\app.py" "$out\app"
Copy-Item "$root\src\router.py" "$out\src"
Copy-Item "$root\.streamlit\config.toml" "$out\.streamlit"
foreach ($f in "thresholds.json", "routing_analysis.md", "error_analysis.md", "model_comparison.png", "threshold_tradeoff.png", "distilbert_confusion_matrix.png") {
    if (Test-Path "$root\results\$f") { Copy-Item "$root\results\$f" "$out\results" }
}

Write-Host ""
Write-Host "Done. Upload everything inside this folder to your Hugging Face Space:"
Write-Host $out
Get-ChildItem -Recurse -Force $out | Where-Object { -not $_.PSIsContainer } | ForEach-Object { Write-Host ("  " + $_.FullName.Substring($out.Length + 1)) }