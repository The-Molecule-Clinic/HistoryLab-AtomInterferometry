# archive/

Устаревшие и промежуточные артефакты, перенесённые из корня `~/` при сборке
репозитория (инспекция 2026-12-08). Всё обратимо: файлы перемещены, а не
удалены; ни один активный модуль репозитория на них не ссылается.

## legacy_prototypes/ — ODE/Лагранжевы прототипы (концепция `alpha_H`)

| Файл | Роль |
|---|---|
| `atom_interferometer.py` | ODE-прототип (solve_ivp, 500 траекторий), параметр `alpha_H` |
| `history_test.py` | дубль `atom_interferometer.py` (`omega_history`, `omega_dot_history`) |
| `history_scan.py` | скан инъекций `alpha_H`, CSV-экспорт |
| `four_history_test.py` | сравнение 4 историй |
| `phase_history_test.py` | фазовый след истории через действие |
| `phase_echo_test.py` | phase-echo (+Ω→−Ω), Лагранжиан |
| `scaling_test.py` | residual-скан по действиям траекторий |

Концепция `alpha_H` сознательно вытеснена из финального протокола;
функционально покрыты `hdx001.py` (reversal + scaling-скан) и
`tests/test_blind_injection.py`.

## streamlit_generations/ — промежуточные генерации Streamlit-оболочки

| Файл | Роль |
|---|---|
| `historylab_dashboard.py` | самый полный UI (не выбран как финальный) |
| `historylab_v3.py` | blind-campaign (промежуточная генерация) |
| `historylab_v4.py` | Monte-Carlo валидация pipeline (промежуточная) |

Выбранная генерация — `history_experiment_final.py` («FINAL PROTOCOL v1»)
→ перенесена в `dashboard/app.py`.

## migrated_sources/ — оригиналы перенесённого кода

| Оригинал | Назначение в репозитории |
|---|---|
| `blind_injection_test.py` | → `tests/test_blind_injection.py` (pytest-обёртка: null-совместимость при A=0 + восстановление впрыснутого сигнала в 3σ) |
| `history_experiment_final.py` | → `dashboard/app.py` (копия без изменений) |