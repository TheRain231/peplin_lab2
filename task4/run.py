import csv
import io
import os
import subprocess
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
subprocess.run(["gcc-14", "-O3", "-fopenmp", "task4.c", "-lm", "-o", "task4"], check=True)

sizes = [1024, 4096, 16384, 65536, 262144, 1048576]
threads = [1, 2, 4, 8]
generators = ["mcg59", "sobol"]
cases = {
    1: [100, 100, 0.05, 0.2, 1],
    2: [100, 100, 0.05, 0.1, 1],
    3: [100, 100, 0.05, 0.4, 1],
    4: [100, 100, 0.05, 0.2, 0.25],
    5: [100, 100, 0.05, 0.2, 2],
    6: [100, 120, 0.05, 0.2, 1],
}
rows = []
for case, parameters in cases.items():
    for generator in generators:
        for N in sizes:
            for p in (threads if case == 1 else [1]):
                for repeat in range(3 if case == 1 else 1):
                    command = ["./task4", N, p, generator, "call"] + parameters
                    result = subprocess.run(list(map(str, command)), capture_output=True, text=True, check=True)
                    row = next(csv.DictReader(io.StringIO(result.stdout)))
                    row.update(case=case, repeat=repeat + 1, S0=parameters[0], K=parameters[1],
                               r=parameters[2], sigma=parameters[3], T=parameters[4])
                    rows.append(row)
        print(case, generator, "готово", flush=True)

with open("results.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print("Сохранён results.csv.")
