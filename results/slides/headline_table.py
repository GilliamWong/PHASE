"""One row per live session (new setup): human time, successes and efficiency. Reads training logs only.
python results/slides/headline_table.py  ->  results/slides/headline.csv and a printed summary."""
import csv, glob, json, os
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = "results"
METHODS = [("no asking", "bcall"), ("asking", "stuck"), ("random asking", "randomask"), ("RLIF", "rlif"), ("RLIF, penalty 10", "rlif10"),
           ("Reward-DAgger-style", "rewarddagger")]
rows = []
for person in ("william", "david", "ben"):
    for task, folder, steps in (("Can", "sessions", 30000), ("Lift", "lift_sessions", 10000)):
        for method, pat in METHODS:
            for run in sorted(glob.glob(f"{ROOT}/{person}_run_results/{folder}/live_norot_fixed_{task.lower()}_{pat}_v2_*")):
                cfg = json.load(open(run + "/config.json"))
                a = EventAccumulator(run, size_guidance={"scalars": 0}); a.Reload(); tags = a.Tags()["scalars"]
                if "training/success" not in tags: continue
                s = np.array([x.step for x in a.Scalars("training/success")])
                if s.max() < 0.95 * steps: continue  # stopped sessions are left out
                g = lambda t: np.array([x.value for x in a.Scalars("training/" + t)])
                k = s <= steps
                ok, f, L = g("success")[k], g("intervention_fraction")[k], g("length")[k]
                held = g("handover_held_steps")[k] if "training/handover_held_steps" in tags else 0 * L
                human = f * L + held
                trail = np.array([ok[max(0, i - 19):i + 1].mean() if i >= 19 else np.nan for i in range(len(ok))])
                hit80 = np.flatnonzero(trail >= 0.8)
                last = s[k] > steps * 2 / 3
                rows.append(dict(person=person, task=task, method=method, seed=cfg.get("seed"), run=os.path.basename(run),
                                 episodes=len(ok), successes=int(ok.sum()), human_steps=int(round(human.sum())),
                                 successes_per_1k_human_steps=round(1000 * ok.sum() / max(human.sum(), 1), 2),
                                 human_steps_per_success=round(human.sum() / max(ok.sum(), 1), 1),
                                 success_last_third=round(float(ok[last].mean()), 3),
                                 episodes_helped=round(float(np.mean(human > 0)), 3),
                                 human_steps_to_80pct=int(human[:hit80[0] + 1].sum()) if len(hit80) else ""))
with open(f"{ROOT}/slides/headline.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'person':8s} {'task':5s} {'method':22s} {'seed':>4s} {'eps':>4s} {'succ':>4s} {'human':>6s} {'succ/1k':>7s} {'h/succ':>6s} {'last1/3':>7s} {'helped':>6s} {'to80%':>6s}")
for r in rows:
    print(f"{r['person']:8s} {r['task']:5s} {r['method']:22s} {r['seed']:>4} {r['episodes']:>4d} {r['successes']:>4d} {r['human_steps']:>6d} {r['successes_per_1k_human_steps']:>7.1f} {r['human_steps_per_success']:>6.1f} {r['success_last_third']:>7.0%} {r['episodes_helped']:>6.0%} {r['human_steps_to_80pct']!s:>6s}")
# Asking vs no asking, per person and task, and the average across them (geometric mean of ratios)
print()
ratios = []
for person in ("william", "david", "ben"):
    for task in ("Can", "Lift"):
        pick = lambda m: [r for r in rows if r["person"] == person and r["task"] == task and r["method"] == m and r["seed"] == 42]
        a, b = pick("asking"), pick("no asking")
        if a and b:
            ra = a[0]["successes_per_1k_human_steps"] / b[0]["successes_per_1k_human_steps"]
            ratios.append(ra)
            print(f"{person:8s} {task:5s}: successes per 1k human steps, no asking {b[0]['successes_per_1k_human_steps']:.1f} -> asking {a[0]['successes_per_1k_human_steps']:.1f} (x{ra:.2f}); "
                  f"human steps {b[0]['human_steps']} -> {a[0]['human_steps']}")
print(f"geometric mean over {len(ratios)} person-task pairs: x{np.exp(np.mean(np.log(ratios))):.2f}; median x{np.median(ratios):.2f}; asking better in {sum(r > 1 for r in ratios)} of {len(ratios)}")
for m in ("no asking", "asking", "random asking", "RLIF", "Reward-DAgger-style"):
    v = [r["successes_per_1k_human_steps"] for r in rows if r["method"] == m and r["seed"] == 42]
    print(f"  {m:20s}: mean successes per 1k human steps over {len(v)} sessions: {np.mean(v):.1f}" if v else f"  {m}: none")
