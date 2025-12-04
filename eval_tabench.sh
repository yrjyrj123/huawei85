#!/bin/bash
rm -rf /app/TableBench/eval_examples/evaluation_results/*
rm -rf /app/TableBench/eval_examples/inference_results/*
rm -rf /app/TableBench/eval_examples/parsed_results/*
cp /app/result/tabench_result.jsonl /app/TableBench/eval_examples/inference_results
cd /app/TableBench
python3 ./parse_tablebench_instruction_response_script.py > /dev/null 2>&1
python3 ./eval_tablebench_script.py > /dev/null 2>&1
cat /app/TableBench/eval_examples/evaluation_results/llm_eval_type_results.csv