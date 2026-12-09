import os
import subprocess
import tempfile
import textwrap
import json
from typing import Dict, Any, List

class DiagnosticSandbox:
    """
    A secure environment to execute diagnostic scripts and analyze ML artifacts.
    """
    def __init__(self):
        self.workdir = tempfile.mkdtemp(prefix="aida_sandbox_")
        print(f"[Sandbox] Initialized at {self.workdir}")

    def upload_file(self, filename: str, content: str):
        path = os.path.join(self.workdir, filename)
        with open(path, "w") as f:
            f.write(content)
        return path

    def run_python_script(self, script_name: str) -> Dict[str, Any]:
        """
        Executes a Python script within the sandbox and captures output.
        """
        script_path = os.path.join(self.workdir, script_name)
        try:
            result = subprocess.run(
                ["python3", script_path],
                cwd=self.workdir,
                capture_output=True,
                text=True,
                timeout=30
            )
            return {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {"error": "Timeout", "exit_code": 124}

class AiDaAgent:
    """
    Expert AI Diagnostic Agent that uses sandboxed execution for deep analysis.
    """
    def __init__(self):
        self.sandbox = DiagnosticSandbox()
        
    def diagnose_scoring_mismatch(self, swift_scores_csv: str, os_scores_csv: str):
        """
        Orchestrates the diagnosis of scoring differences between pipelines.
        """
        print("\n--- Starting Deep Scoring Diagnosis ---")
        
        # 1. Prepare Sandbox with data
        self.sandbox.upload_file("swift_scores.csv", swift_scores_csv)
        self.sandbox.upload_file("os_scores.csv", os_scores_csv)
        
        # 2. Generate and run comparison script
        # This is what the agent would dynamically generate based on the schema
        compare_script = textwrap.dedent("""
            import pandas as pd
            import numpy as np

            def analyze():
                s = pd.read_csv('swift_scores.csv')
                o = pd.read_csv('os_scores.csv')
                
                # Check for row count mismatch
                if len(s) != len(o):
                    print(f"CRITICAL: Row count mismatch. Swift: {len(s)}, OS: {len(o)}")
                    return

                # Calculate deltas
                diff = s['score'] - o['score']
                max_diff = diff.abs().max()
                mean_diff = diff.abs().mean()
                
                results = {
                    "max_delta": float(max_diff),
                    "mean_delta": float(mean_diff),
                    "mismatch_count": int((diff.abs() > 1e-6).sum())
                }
                print(f"ANALYSIS_RESULT:{json.dumps(results)}")

            if __name__ == "__main__":
                analyze()
        """)
        
        self.sandbox.upload_file("compare.py", compare_script)
        print("[Agent] Created comparison script. Running in sandbox...")
        
        execution = self.sandbox.run_python_script("compare.py")
        
        # 3. Process Sandbox Output
        if execution["exit_code"] == 0:
            for line in execution["stdout"].splitlines():
                if line.startswith("ANALYSIS_RESULT:"):
                    analysis = json.loads(line.split(":", 1)[1])
                    self._interpret_results(analysis)
                    return
        
        print(f"[Agent] Diagnosis failed: {execution['stderr']}")

    def _interpret_results(self, analysis: Dict[str, Any]):
        """
        Final reasoning step based on sandbox evidence.
        """
        print("\n[Agent Observations]")
        print(f"- Max Deviation: {analysis['max_delta']:.10f}")
        print(f"- Significant Mismatches (>1e-6): {analysis['mismatch_count']}")
        
        if analysis['max_delta'] < 1e-4:
            print("[Diagnosis] Root cause: Floating point precision divergence.")
            print("Recommendation: Standardize numeric types (fp32 vs fp64) across compute kernels.")
        else:
            print("[Diagnosis] Root cause: Structural model mismatch or feature pipeline drift.")
            print("Recommendation: Verify feature engineering logic and tree-traversal implementation.")

if __name__ == "__main__":
    # Mock data for the demonstration
    swift_data = "id,score\n1,0.957234\n2,0.123456\n3,0.888888"
    os_data = "id,score\n1,0.957235\n2,0.123456\n3,0.888887"
    
    agent = AiDaAgent()
    agent.diagnose_scoring_mismatch(swift_data, os_data)
