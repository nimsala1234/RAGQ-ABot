# Evaluation protocol
1. Open your actual handbook. Write 20–30 answerable questions and record every known supporting physical PDF page (first page = 1). Separate multiple page numbers with semicolons. Add a concise reference answer. Do not use guessed page numbers.
2. Save `questions.csv` (header already supplied). Run `python evaluate.py --pdf data/handbook.pdf`.
3. Compare K=3, 5, 10. The script reports unique-page precision and recall on retrieved chunks before threshold filtering; this is not conventional chunk-level Precision@K. Retrieval latency excludes index construction.
4. Optional: run `python evaluate.py --generate` while Ollama is running. The output includes answer, cited pages, citation-page precision and generation latency. Review claims manually against the evidence; a valid page reference alone does not establish faithfulness.
5. Separately test five out-of-scope questions in the app. Record whether it abstains rather than inventing a policy. Manually grade answer correctness (0 incorrect, 1 partly correct, 2 correct) and claim-level citation support (supported claims / factual claims).
6. Replace the report's pending evaluation section with your actual results and add your repository URL. No real handbook results are supplied.
