"""
MASTER RUNNER — Wikipedia Clickstream & ChatGPT Topic Analysis
Runs all 5 steps in sequence and generates final results.

Usage: python run_all.py
"""

import subprocess
import sys
import os
import time

print("╔══════════════════════════════════════════════════════════╗")
print("║   Wikipedia Clickstream & ChatGPT Topic Analysis        ║")
print("║   Hackathon Project — Full Pipeline Runner               ║")
print("╚══════════════════════════════════════════════════════════╝")
print()

steps = [
    ("step1_data_collection.py", "Data Collection & Cleaning"),
    ("step2_tfidf.py",           "TF-IDF Feature Extraction"),
    ("step3_lda.py",             "LDA Topic Modelling"),
    ("step4_regression.py",      "Linear Regression"),
    ("step5_network.py",         "Network Analysis"),
]

results = {}
start_total = time.time()

for script, description in steps:
    print(f"\n{'─' * 60}")
    print(f"▶  Running: {description}")
    print(f"{'─' * 60}")
    
    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, script],
            capture_output=False,
            text=True,
            timeout=300
        )
        elapsed = time.time() - start
        
        if result.returncode == 0:
            results[script] = ('✅ PASSED', elapsed)
            print(f"\n✅ {description} completed in {elapsed:.1f}s")
        else:
            results[script] = ('❌ FAILED', elapsed)
            print(f"\n❌ {description} FAILED")
            
    except subprocess.TimeoutExpired:
        results[script] = ('⏱ TIMEOUT', 300)
        print(f"\n⏱ {description} timed out")
    except Exception as e:
        results[script] = (f'❌ ERROR: {e}', 0)
        print(f"\n❌ Error: {e}")

total_time = time.time() - start_total

print(f"\n\n{'═' * 60}")
print("PIPELINE SUMMARY")
print(f"{'═' * 60}")
for script, (status, elapsed) in results.items():
    description = dict(steps).get(script, script)
    print(f"  {status}  {description:40s}  {elapsed:.1f}s")

print(f"\n  Total time: {total_time:.1f}s")
print(f"\n📁 Output files generated:")

output_files = [
    "clickstream_clean.csv",
    "chatgpt_subgraph.csv",
    "page_stats.csv",
    "tfidf_keywords.csv",
    "top_keywords.json",
    "doc_topic_assignments.csv",
    "topic_summary.json",
    "regression_results.csv",
    "feature_importance.csv",
    "regression_summary.json",
    "node_metrics.csv",
    "edge_list.csv",
    "graph_data.json",
]

for f in output_files:
    exists = "✅" if os.path.exists(f) else "❌"
    size = f" ({os.path.getsize(f):,} bytes)" if os.path.exists(f) else ""
    print(f"  {exists} {f}{size}")

print("\n🎉 Pipeline complete! Open dashboard.html to explore results.")
