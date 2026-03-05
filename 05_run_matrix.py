import subprocess
import time

ranks = [8, 16]
learning_rates = [1e-4, 5e-4]
steps = [500, 1000]


total_runs = len(ranks) * len(learning_rates) * len(steps)
current_run = 1

print(f"Initializing Matrix... Total experiments queued: {total_runs}")

for r in ranks:
    for lr in learning_rates:
        for s in steps:
            print(f"\n[{current_run}/{total_runs}] Launching script for Rank={r}, LR={lr}, Steps={s}")
            
            command = [
                "python", "04_train_sweep.py",
                "--rank", str(r),
                "--lr", str(lr),
                "--steps", str(s)
            ]
            
            start_time = time.time()
            subprocess.run(command)
            end_time = time.time()
            
            print(f"Run {current_run} finished in {(end_time - start_time) / 60:.2f} minutes.")
            current_run += 1

print("\n ALL EXPERIMENTS COMPLETE! Check the 'sweep_eval' folder.")