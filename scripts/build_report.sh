#!/usr/bin/env bash
# Build docs/MLOps_Assignment01_Report.{docx,pdf} from docs/REPORT.md (needs pandoc + Chrome or xelatex)
set -euo pipefail
TMP=$(mktemp -d)
cd "$(dirname "$0")/../docs"
pandoc REPORT.md -o MLOps_Assignment01_Report.docx --resource-path=.:.. --toc --toc-depth=1
cat > $TMP/report.css <<'CSS'
body{font-family:-apple-system,"Helvetica Neue",Arial,sans-serif;font-size:10.5pt;line-height:1.45;max-width:none;margin:0;color:#1d1d1f}
h1{font-size:15pt;border-bottom:2px solid #c0392b;padding-bottom:3px;margin-top:22px;color:#2d3436}
h1.title{font-size:20pt;border:none;text-align:center;margin-bottom:2px}
p.subtitle,p.author,p.date{text-align:center;margin:2px 0;color:#555}
table{border-collapse:collapse;width:100%;font-size:9pt;margin:8px 0}
th,td{border:1px solid #ccc;padding:3px 6px;text-align:left}th{background:#f2f2f2}
figure{margin:10px 0;text-align:center;page-break-inside:avoid}img{max-width:100%}
figcaption{font-size:8.5pt;color:#666;font-style:italic}
code{font-size:8.8pt;background:#f5f5f5;padding:0 2px}
nav#TOC{display:none}
@page{size:A4;margin:16mm 15mm}
CSS
pandoc REPORT.md -s -o $TMP/report.html --resource-path=.:.. --embed-resources --css $TMP/report.css \
  --metadata pagetitle="MLOps Assignment 01"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --no-pdf-header-footer --print-to-pdf="$PWD/MLOps_Assignment01_Report.pdf" "file://$TMP/report.html" 2>/dev/null
ls -la MLOps_Assignment01_Report.*
