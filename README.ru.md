# HistoryLab

[English README](README.md)

Архивные версии: [v0.2.0](https://doi.org/10.5281/zenodo.25600874), [v0.1.0](https://doi.org/10.5281/zenodo.25267750); [общий DOI всех версий](https://doi.org/10.5281/zenodo.25267749).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25600874.svg)](https://doi.org/10.5281/zenodo.25600874)

**Author:** [Valerii Soboliev (ORCID)](https://orcid.org/0009-0005-1186-2137) · [Release v0.2.0](https://github.com/The-Molecule-Clinic/HistoryLab-AtomInterferometry/releases/tag/v0.2.0)

Вычислительный протокол **History Dependence Experiment (HDX)**: проверка
гипотезы о том, остаётся ли воспроизводимый остаток (residual) после полного
вычитания стандартной физической модели (гравитация + ротационный/Sagnac
вклад в интерферометре).

## Связанное исследование: контрольные тесты GW150914-подобного рингдауна

[![DOI отчёта](https://zenodo.org/badge/DOI/10.5281/zenodo.25646824.svg)](https://doi.org/10.5281/zenodo.25646824)

Отдельный [технический отчёт HistoryLab GW Ringdown v1.0](https://doi.org/10.5281/zenodo.25646824) исследует область применимости модели и чувствительность на данных шума GWOSC вне события, синтетических инъекциях и численно-релятивистских эталонах. В 360 парных контролях H1/L1 порог превысили 3/180 нулевых контролей, 74/90 сильных синтетических инъекций и 0/90 численно-релятивистских эталонных инъекций (последние не являются классом с известным наличием обертона).

**Научный статус: UNKNOWN / NOT_ADMITTED.** Наблюдаемый рингдаун GW150914 не анализировался методом подгонки модели; астрофизический вывод не заявлен. В архиве Zenodo доступны отчёт, сохранённые результаты, контрольные суммы и проверочный скрипт (MIT). Отчёт и производные результаты — CC BY 4.0; вычислительный GW-адаптер и исходные/модельные массивы не распространяются. Это отдельная научная запись, а не новая версия ПО для атомной интерферометрии.

## Связанное исследование: влияние пропущенных мод на спектроскопию рингдауна

[![DOI технической заметки](https://zenodo.org/badge/DOI/10.5281/zenodo.25653842.svg)](https://doi.org/10.5281/zenodo.25653842)

Отдельная [техническая заметка v1.0](https://doi.org/10.5281/zenodo.25653842) оценивает контрольные сигналы с известными коэффициентами на выбранных публичных шумовых данных GWOSC O1/O4. В одном смешанном нулевом контроле добавление конкурирующих мод снизило ложную поддержку обертона 221 с 580/960 до 0/960 (O4) и с 310/960 до 0/960 (O1). При SNR 6 истинноположительное восстановление составило лишь 37/960 и 19/960 соответственно. Медианный условный проекционный SNR в отдельном диагностическом тесте составил 1,072. Последующие независимые от настройки тесты физических мод выявили сохраняющуюся ложную поддержку и потери чувствительности.

**Научный статус: UNKNOWN / NOT_ADMITTED.** Реальное окно события не подгонялось и не интерпретировалось. Пакет Zenodo CC BY 4.0 содержит отчёт, приложения, графики, производные таблицы оценок и проверочные скрипты арифметики, но не обеспечивает полный независимый повтор вычисления правдоподобия. Закрытый адаптер и сырые сторонние данные не распространяются. Это отдельная техническая заметка, а не релиз ПО или заявление об открытии новой физики.

## Quick Start

Reproduce the HDX-001 synthetic null and signal-injection controls from the `v0.2.0` release. Use Python 3.11 or newer. No Ollama or GPU is needed.

```bash
git clone --branch v0.2.0 --depth 1 https://github.com/The-Molecule-Clinic/HistoryLab-AtomInterferometry.git
cd HistoryLab-AtomInterferometry
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m analysis.published_benchmark
```

**Expected:** `ALL CHECKS PASSED`. Both AIC and BIC select the null model (`M0`) for the simulated null control and a non-null model when a synthetic signal is injected. `physics_claim` remains `BLOCKED`: this is a simulation check, not experimental validation.

## Главное правило

Один вычислительный прогон **никогда не объявляет новую физику**.
Порог обнаружения: `DISCOVERY_Z = 5.0` (`|Z| >= 5` — только
`CANDIDATE_ANOMALY`, требующий независимой репликации, reversal-тестов,
blind-анализа и контроля систематик). Статус-машина:

| Условие | Статус |
|---|---|
| `sigma_total == 0` и residual == 0 | `NULL_CONTROL` |
| `sigma_total == 0`, residual != 0 | `INVALID_UNCERTAINTY` |
| систематика > 50% от sigma_total | `SYSTEMATICS_DOMINATE` |
| \|Z\| < 2 | `NULL_COMPATIBLE` |
| 2 <= \|Z\| < 5 | `INTERESTING_BUT_NOT_SIGNIFICANT` |
| \|Z\| >= 5 | `CANDIDATE_ANOMALY` |

## Структура

```
historylab.py            CLI-анализ JSON-измерений (статус-машина, порог Z=5)
hdx001.py                Monte-Carlo протокол HDX-001 (reversal + scaling + permutation)
docs/EXPERIMENTAL_PROTOCOL.md  строгий протокол HDX-001: гипотезы H_M/H_H, трёхэтапная
                          схема, каналы D_odd/D_even, модели M0–M4, бюджет 10 систематик
core/                    numpy-стек: statistics.py (ЕДИНСТВЕННЫЙ модуль статистики),
                         physics.py, analysis.py, physical_model.py, analyze.py (V6);
                         status.py — stdlib-only, единый источник истины статус-машины;
                         scaling_models.py — сравнение моделей M0–M4 (AIC/BIC) и
                         бюджет систематики (см. ниже)
physics/standard_model.py  dataclass стандартной модели (гравитация + rotated/Sagnac)
analysis/physical_run.py   физический null-контроль HDX-PHYSICAL-001
analysis/published_benchmark.py  контрольный прогон на параметрах литературы
                             (87Rb, Peters 2001 / Barrett 2014; см. ниже)
llm/bambino.py             интеграция с локальным Ollama (bambino:latest)
lab_agent.py               локальный научный агент поверх результатов
config/experiment.json       живая конфигурация V6 (загружается core/physical_model.py)
config/experiment.yaml       легаси-запись дизайна HDX-PHYSICAL-001 (кодом не читается)
dashboard/app.py         Streamlit-интерфейс «FINAL PROTOCOL v1»
tests/                   pytest-набор (null-control, статус-машина, blind-injection,
                         регрессия scaling-скана, покрытие V6 и воспроизводимость артефактов)
archive/                 устаревшие прототипы и промежуточные генерации (см. archive/README.md)
results/, reports/       артефакты прогонов (JSON + txt-отчёты)
```

## Протокол HDX-001 и модуль сравнения моделей

Полный научный документ протокола — [`docs/EXPERIMENTAL_PROTOCOL.md`](docs/EXPERIMENTAL_PROTOCOL.md):
постановка стандартной марковской гипотезы `X(t_0) -> X(t)` против альтернативы
с зависимостью от предыстории вращения `X(t_0), Q(t_0) -> X(t)`, трёхэтапная
схема (подготовка с `Omega != 0` в течение `T_prep` -> изоляция и выравнивание
`r, v, p, E_int, T_atom` -> освобождение и интерферометрическое считывание с
реверсом `±Omega`), формулы нечётного/чётного каналов и пять конкурирующих
феноменологических моделей `M0`–`M4`.

Модуль `core/scaling_models.py` (numpy-only) реализует аналитический stage:

- `fit_model(...)` / `run_protocol(...)` — фиттинг и сравнение всех 5 моделей
  по информационным критериям `AIC = chi2 + 2k` и `BIC = chi2 + k*ln(n)`;
  экспоненциальные модели `M3/M4` фиттируются детерминированным двухэтапным
  логарифмическим сканом по `tau` (без scipy);
- **обязательное вычитание стандартной модели**: сравнение M0–M4 для сырых
  реверсных пар (`phi_plus/phi_minus`) всегда выполняется на остатке
  `R_odd = D_odd_meas - D_odd_std`; сырые данные без стандартного предсказания
  (`standard_odd_fn` или `D_odd_standard`, например кориолисов отклик из
  `core/physical_model.py`) отклоняются с `ValueError` — иначе известная
  стандартная физика ошибочно «выигрывает» как M1/M2;
- **идентифицируемость `tau`**: дизайн должен содержать нетривиальную сетку
  времён считывания (`std(T) > 0`; для M4 дополнительно вариация `T_prep`).
  На константном `T` модели `M3/M4` выдают `status =
  UNIDENTIFIABLE_DESIGN` (`AIC = BIC = inf`) и исключаются из выбора победителя
  вместо падения с ошибкой;
- `compute_systematic_budget(...)` — бюджет из 10 систематических эффектов,
  включая физическую связку гравитационного градиента с остаточными
  положениями/скоростями (`T_zz = ∂g/∂z` — градиент гравитационного ускорения,
  с⁻²): `delta_phi_gg = k_eff * T_zz * (Delta z + Delta v_z * T) * T^2`;
- полная неопределённость `sigma_total = sqrt(sigma_stat^2 + sigma_sys^2)`
  комбинируется каноническими `core.statistics.combine_errors`, а вердикт
  проходит через `core.status.classify_status()` (включая правило
  `SYSTEMATICS_DOMINATE` при систематике > 50%); регрессии — в
  `tests/test_scaling_models.py`.

### Контрольная валидация на параметрах литературы (⁸⁷Rb)

`analysis/published_benchmark.py` — воспроизводимый контрольный расчёт на
опубликованных параметрах классического трёхимпульсного
($\pi/2 - \pi - \pi/2$) интерферометра Маха — Цендера на холодных $^{87}$Rb
(линия $D_2$, $\lambda = 780.24$ нм, $k_{\text{eff}} = 4\pi/\lambda \approx
1.6106\times10^7\ \text{м}^{-1}$, $T \in [0.05, 0.20]$ с, поперечная скорость
пучка $v_\perp = 1$ см/с, угловая скорость порядка вращения Земли
$\Omega_\oplus \approx 7.292\times10^{-5}$ рад/с с контролируемым реверсом
$\pm\Omega$). Эталонные ссылки на аналитическую кориолисову формулу
$\Delta\phi_{\text{cor}} = 2 k_{\text{eff}} (\Omega \times v_\perp) T^2$:
Peters, Chung & Chu, *Metrologia* **38**, 25 (2001); Barrett et al.,
*Comptes Rendus Physique* **15**, 875–883 (2014), arXiv:1412.0711.

Команда запуска воспроизводимого примера:

```bash
.venv/bin/python -m analysis.published_benchmark
```

Контроль (детерминированный seed `20261216`, кампания из 24 точек, полное
вычитание стандартной физики через `standard_odd_fn` и бюджет 10
систематик) подтверждает: (1) тождество кориолисовой фазы
`core/physical_model.py` с literature-формулой до машинной точности
float64 (относительная ошибка ~2.3e-16 < 1e-12); (2) отсутствие ложного
срабатывания — нулевая модель `M0` побеждает по AIC и BIC при per-record
$|Z| < 2$; (3) уверенное распознавание слабого инъектированного сигнала
истории ($A\Omega$, $A = 25$) на том же фоне: `best_aic/best_bic != M0`
при значимости амплитуды $|Z| \ge 5$. Регрессии — в
`tests/test_published_benchmark.py`. Прогон печатает сводку в stdout и
**не трогает** артефакты `results/*.json`; каждый результат несёт
`"physics_claim": "BLOCKED"` (воспроизведение контрольных параметров
симуляции, а не сырые данные стенда).

### Academic annotation (draft for Zenodo / arXiv / GitHub)

*History Dependence Experiment HDX-001: a computational null-control protocol
for cold-atom interferometry.* We present HDX-001, a three-stage computational
protocol testing whether the dynamics of ultracold ⁸⁷Rb atoms in a
light-pulse atom interferometer depend on the history of an applied rotation
`Omega != 0` accumulated during a preparation time `T_prep`, beyond the
standard Markovian state dependence. The experiment contrasts the null
hypothesis `X(t_0) -> X(t)` with the alternative `X(t_0), Q(t_0) -> X(t)` via
the odd/even decomposition of `+Omega/-Omega` reversal pairs, and compares
five phenomenological response models (M0–M4) by AIC/BIC under a
ten-component systematic error budget that couples a residual gravity gradient
to cloud position and velocity offsets. Verdicts are produced exclusively by a
pre-registered status machine with a |Z| >= 5 discovery threshold.
**HDX-001 остаётся вычислительным протоколом на синтетических данных; научная гипотеза экспериментально не подтверждена.** Версия 0.2.0 добавляет [отдельную численную проверку и проверку чтения опубликованных лабораторных данных](reports/public_data_validation_20261224/README.md) Berkeley и Imperial College London (AION). 11 измерений Berkeley и 11 таблиц AION (135 686 строк, не независимых экспериментов) используются только для проверки общей статистической арифметики. Сторонние датасеты не входят в репозиторий. Результат не устанавливает частоту ложных научных открытий; физические утверждения остаются BLOCKED.

## Установка

Среда — изолированный venv, управляемый uv (Python 3.11+; код использует
`datetime.UTC`). Системный `pip` не используется.

```bash
cd ~/HistoryLab
uv venv .venv                        # создать окружение (пропустить, если .venv уже есть)
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Запуск

```bash
python3 hdx001.py                        # Monte-Carlo протокол (~30 c)
python3 historylab.py [results/*.json]   # CLI-анализ (обращается к Ollama bambino)
PYTHONPATH=. python3 analysis/physical_run.py   # физический null-контроль
.venv/bin/python -m analysis.published_benchmark  # literature-бенчмарк 87Rb
python3 -m core.analyze                  # V6-конвейер (cwd = корень репозитория)
streamlit run dashboard/app.py           # интерактивный дашборд (только по команде)
```

## Верификация

После любой правки Python-кода обязательно:

```bash
ruff check .
pytest
```

## Научные оговорки

**Систематики.** Индивидуальные систематические составляющие (лазер,
магнитная, ротационная, градиентная) комбинируются в квадратуре (RSS):
σ_sys = √(Σσᵢ²), σ_total = √(σ_stat² + σ_sys²) (`calculate()` в
historylab.py). Если σ_sys > 50% от σ_total — статус `SYSTEMATICS_DOMINATE`:
остаток не интерпретируется, пока не улучшен контроль систематик.

**Допущения моделей.**

- Модель V6 (core/physical_model.py) вычисляет фазу в ведущем порядке:
  φ_g = −k_eff·g·T², φ_cor = 2·k_eff·(Ω_earth+ω)·v_perp·T²; кориолисов
  вклад пропорционален поперечной скорости v_perp и при v_perp = 0
  полностью исчезает — конфигурация «rotation-blind»
  (odd_sensitivity = 0), reversal-тест +Ω/−Ω неинформативен.
- physics/standard_model.py использует феноменологический ротационный член
  с явно заданным area_factor = 1.0: это reference-модель, а не вывод из
  первых принципов.
- standard_phase() в hdx001.py — null-control: HISTORY_COEFFICIENT = 0.0,
  остаток под H0 есть чистый шум Монте-Карло (искусственный сигнал истории
  выключен).

**Статус модулей.**

- Каноническая статистика — core/statistics.py (numpy): odd / combine_errors /
  z_score определены только там.
- historylab.py, hdx001.py, physics/standard_model.py — намеренно
  stdlib-only зеркала; синхронизация формул с ядром защищена регрессионными
  тестами (tests/test_scaling_regression.py, tests/test_status_machine.py).
- core/status.py — единый источник истины статус-машины.
- archive/ — легаси-прототипы: исключены из ruff и pytest, в активный
  контур не входят и не импортируются.

**Воспроизводимость артефактов.** Файлы results/ регенерируются только
явной командой (никаких тихих перезаписей): `python3 -m core.analyze`
(V6, seed 20260915), `PYTHONPATH=. python3 analysis/physical_run.py`
(HDX-PHYSICAL-001, seed 7319), `python3 hdx001.py` (HDX-001, seed 7319).
Тесты tests/test_artifact_reproducibility.py воспроизводят артефакты в
памяти с теми же seed'ами, не трогая закоммиченные файлы.

Один вычислительный прогон никогда не объявляет новую физику: |Z| ≥ 5 даёт
только `CANDIDATE_ANOMALY`, требующий независимой репликации, reversal-тестов,
blind-анализа и контроля систематик.