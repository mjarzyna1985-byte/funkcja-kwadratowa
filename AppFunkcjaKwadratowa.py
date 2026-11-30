from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

MODES = [
    "1. Postać ogólna (a, b, c)",
    "2. Postać kanoniczna (a, p, q)",
    "3. Wierzchołek (p, q) oraz punkt (x0, y0)",
    "4. Postać iloczynowa (a, x1, x2)",
    "5. Trzy punkty (x1, y1), (x2, y2), (x3, y3)",
]


def parse_optional_float(raw: str) -> float | None:
  cleaned = raw.strip().replace(",", ".")
  if not cleaned:
    return None
  return float(cleaned)


def collect_required_floats(
    keys: list[str], raw_inputs: dict[str, str], label_prefix: str = "parametru"
) -> tuple[dict[str, float], list[str]]:
  parsed: dict[str, float] = {}
  missing: list[str] = []

  for key in keys:
    raw_val = raw_inputs.get(key, "")
    try:
      val = parse_optional_float(raw_val)
    except ValueError as exc:
      raise ValueError(
          f"Niepoprawna liczba dla {label_prefix} '{key}': '{raw_val}'."
      ) from exc

    if val is None:
      missing.append(key)
    else:
      parsed[key] = val

  return parsed, missing


def solve_from_mode(
    mode: str, raw_inputs: dict[str, str]
) -> tuple[float, float, float, list[tuple[float, float, str]]]:
  """Wyznacza (a, b, c, extra_points) lub rzuca ValueError z informacją o brakach."""
  if mode == MODES[0]:
    parsed, missing = collect_required_floats(["a", "b", "c"], raw_inputs)
    if missing:
      raise ValueError(
          f"Brakuje parametrów dla postaci ogólnej: {', '.join(missing)}."
      )
    a, b, c = parsed["a"], parsed["b"], parsed["c"]
    if np.isclose(a, 0.0, atol=1e-15):
      raise ValueError(
          "Parametr 'a' nie może wynosić 0 — to nie jest funkcja kwadratowa."
      )
    return a, b, c, []

  if mode == MODES[1]:
    parsed, missing = collect_required_floats(["a", "p", "q"], raw_inputs)
    if missing:
      raise ValueError(
          f"Brakuje parametrów dla postaci kanonicznej: {', '.join(missing)}."
      )
    a, p, q = parsed["a"], parsed["p"], parsed["q"]
    if np.isclose(a, 0.0, atol=1e-15):
      raise ValueError(
          "Parametr 'a' nie może wynosić 0 — to nie jest funkcja kwadratowa."
      )
    b = -2 * a * p
    c = a * (p**2) + q
    return a, b, c, []

  if mode == MODES[2]:
    parsed, missing = collect_required_floats(
        ["p", "q", "x0", "y0"], raw_inputs, label_prefix="współrzędnej"
    )
    if missing:
      raise ValueError(
          "Aby wyznaczyć parabolę z wierzchołka i punktu, uzupełnij: "
          + ", ".join(missing)
          + "."
      )
    p, q, x0, y0 = parsed["p"], parsed["q"], parsed["x0"], parsed["y0"]
    dx = x0 - p
    if np.isclose(dx, 0.0, atol=1e-15):
      raise ValueError(
          "Punkt (x0, y0) nie może mieć tej samej współrzędnej x co wierzchołek p."
      )
    a = (y0 - q) / (dx**2)
    if np.isclose(a, 0.0, atol=1e-15):
      raise ValueError(
          "Dla podanych współrzędnych parametr a = 0 (wykres byłby linią poziomą)."
      )
    b = -2 * a * p
    c = a * (p**2) + q
    return a, b, c, [(x0, y0, f"Punkt ({x0:g}, {y0:g})")]

  if mode == MODES[3]:
    parsed, missing = collect_required_floats(["a", "x1", "x2"], raw_inputs)
    if missing:
      raise ValueError(
          f"Brakuje parametrów dla postaci iloczynowej: {', '.join(missing)}."
      )
    a, x1, x2 = parsed["a"], parsed["x1"], parsed["x2"]
    if np.isclose(a, 0.0, atol=1e-15):
      raise ValueError("Parametr 'a' nie może wynosić 0.")
    b = -a * (x1 + x2)
    c = a * x1 * x2
    return a, b, c, []

  if mode == MODES[4]:
    parsed, missing = collect_required_floats(
        ["x1", "y1", "x2", "y2", "x3", "y3"],
        raw_inputs,
        label_prefix="współrzędnej",
    )
    if missing:
      raise ValueError(
          "Aby wyznaczyć parabolę z trzech punktów, uzupełnij: "
          + ", ".join(missing)
          + "."
      )
    xs = np.array([parsed["x1"], parsed["x2"], parsed["x3"]], dtype=float)
    ys = np.array([parsed["y1"], parsed["y2"], parsed["y3"]], dtype=float)

    if len({round(float(v), 12) for v in xs}) < 3:
      raise ValueError("Trzy punkty muszą mieć różne współrzędne x1, x2, x3.")

    vander = np.column_stack([xs**2, xs, np.ones_like(xs)])
    if np.linalg.matrix_rank(vander) < 3:
      raise ValueError("Podane punkty nie wyznaczają jednoznacznej paraboli.")

    a, b, c = np.linalg.solve(vander, ys)
    if np.isclose(float(a), 0.0, atol=1e-12):
      raise ValueError(
          "Podane trzy punkty leżą na linii prostej (a = 0), a nie na paraboli."
      )

    extra = [
        (parsed["x1"], parsed["y1"], f"P1({parsed['x1']:g}, {parsed['y1']:g})"),
        (parsed["x2"], parsed["y2"], f"P2({parsed['x2']:g}, {parsed['y2']:g})"),
        (parsed["x3"], parsed["y3"], f"P3({parsed['x3']:g}, {parsed['y3']:g})"),
    ]
    return float(a), float(b), float(c), extra

  raise ValueError("Nieznany tryb danych wejściowych.")


def compute_roots(a: float, b: float, c: float) -> list[float]:
  delta = b**2 - 4 * a * c
  if delta > 0 and not np.isclose(delta, 0, atol=1e-12):
    sqrt_delta = np.sqrt(delta)
    x1 = (-b - sqrt_delta) / (2 * a)
    x2 = (-b + sqrt_delta) / (2 * a)
    return sorted([float(x1), float(x2)])
  if np.isclose(delta, 0, atol=1e-12):
    return [float(-b / (2 * a))]
  return []


def render_empty_figure() -> plt.Figure:
  fig, ax = plt.subplots(figsize=(8, 4.8))
  ax.set_xlim(-10, 10)
  ax.set_ylim(-10, 10)
  ax.axhline(0, color="black", linewidth=0.8)
  ax.axvline(0, color="black", linewidth=0.8)
  ax.grid(True, linestyle=":", alpha=0.6)
  ax.set_title("Pusty układ współrzędnych — brak aktywnej funkcji")
  ax.set_xlabel("x")
  ax.set_ylabel("f(x)")
  ax.text(
      0.0,
      0.0,
      "Wykres nie został narysowany\nUzupełnij wymagane parametry i kliknij 'Rysuj'",
      ha="center",
      va="center",
      fontsize=10,
      color="#555555",
      bbox={
          "boxstyle": "round,pad=0.5",
          "facecolor": "#f7f7f7",
          "edgecolor": "#cccccc",
      },
  )
  fig.tight_layout()
  return fig


def render_quadratic_figure(
    a: float,
    b: float,
    c: float,
    extra_points: list[tuple[float, float, str]],
) -> plt.Figure:
  p = -b / (2 * a)
  q = a * (p**2) + b * p + c
  roots = compute_roots(a, b, c)

  candidates = (
      [p]
      + [pt[0] for pt in extra_points]
      + [r for r in roots if abs(r - p) <= 40.0]
  )
  max_dist = max((abs(val - p) for val in candidates), default=0.0)
  span = max(6.0, max_dist * 1.25 + 1.0)

  x = np.linspace(p - span, p + span, 600)
  y = a * (x**2) + b * x + c

  fig, ax = plt.subplots(figsize=(8, 4.8))
  ax.plot(
      x,
      y,
      linewidth=2,
      label=f"f(x) = {a:.3g}x² + {b:.3g}x + {c:.3g}",
  )
  ax.axhline(0, color="black", linewidth=0.9)
  ax.axvline(0, color="black", linewidth=0.9)
  ax.axvline(
      p,
      color="gray",
      linestyle="--",
      linewidth=1,
      label=f"Oś symetrii: x = {p:.2f}",
  )
  ax.scatter(
      [p],
      [q],
      color="red",
      zorder=5,
      label=f"Wierzchołek W = ({p:.2f}, {q:.2f})",
  )

  if len(roots) == 2:
    ax.scatter(
        roots,
        [0, 0],
        color="green",
        zorder=5,
        label=f"x₁ = {roots[0]:.2f}, x₂ = {roots[1]:.2f}",
    )
  elif len(roots) == 1:
    ax.scatter(
        roots,
        [0],
        color="green",
        zorder=5,
        label=f"x₀ = {roots[0]:.2f}",
    )

  for px, py, lbl in extra_points:
    ax.scatter([px], [py], color="purple", zorder=6, label=lbl)

  ax.set_title("Wykres funkcji kwadratowej")
  ax.set_xlabel("x")
  ax.set_ylabel("f(x)")
  ax.grid(True, linestyle=":", alpha=0.6)
  ax.legend(loc="best", fontsize=8.5)
  fig.tight_layout()
  return fig


def render_inputs_for_mode(mode: str) -> dict[str, str]:
  raw_inputs: dict[str, str] = {}

  if mode == MODES[0]:
    col1, col2, col3 = st.columns(3)
    raw_inputs["a"] = col1.text_input("Parametr a", key="inp_a_1")
    raw_inputs["b"] = col2.text_input("Parametr b", key="inp_b_1")
    raw_inputs["c"] = col3.text_input("Parametr c", key="inp_c_1")

  elif mode == MODES[1]:
    col1, col2, col3 = st.columns(3)
    raw_inputs["a"] = col1.text_input("Parametr a", key="inp_a_2")
    raw_inputs["p"] = col2.text_input("Współrzędna p", key="inp_p_2")
    raw_inputs["q"] = col3.text_input("Współrzędna q", key="inp_q_2")

  elif mode == MODES[2]:
    col1, col2 = st.columns(2)
    raw_inputs["p"] = col1.text_input("Wierzchołek p", key="inp_p_3")
    raw_inputs["q"] = col2.text_input("Wierzchołek q", key="inp_q_3")
    col3, col4 = st.columns(2)
    raw_inputs["x0"] = col3.text_input("Punkt x0", key="inp_x0_3")
    raw_inputs["y0"] = col4.text_input("Punkt y0", key="inp_y0_3")

  elif mode == MODES[3]:
    col1, col2, col3 = st.columns(3)
    raw_inputs["a"] = col1.text_input("Parametr a", key="inp_a_4")
    raw_inputs["x1"] = col2.text_input("Miejsce zerowe x1", key="inp_x1_4")
    raw_inputs["x2"] = col3.text_input("Miejsce zerowe x2", key="inp_x2_4")

  elif mode == MODES[4]:
    c1, c2 = st.columns(2)
    raw_inputs["x1"] = c1.text_input("Punkt 1: x1", key="inp_x1_5")
    raw_inputs["y1"] = c2.text_input("Punkt 1: y1", key="inp_y1_5")
    c3, c4 = st.columns(2)
    raw_inputs["x2"] = c3.text_input("Punkt 2: x2", key="inp_x2_5")
    raw_inputs["y2"] = c4.text_input("Punkt 2: y2", key="inp_y2_5")
    c5, c6 = st.columns(2)
    raw_inputs["x3"] = c5.text_input("Punkt 3: x3", key="inp_x3_5")
    raw_inputs["y3"] = c6.text_input("Punkt 3: y3", key="inp_y3_5")

  return raw_inputs


def main() -> None:
  st.set_page_config(
      page_title="Wizualizator funkcji kwadratowej", layout="wide"
  )
  st.title("Wizualizator funkcji kwadratowej")
  st.caption(
      "Najpierw wybierz posiadane dane i uzupełnij wymagane parametry. "
      "Wykres pojawi się dopiero po podaniu kompletnego zestawu danych."
  )

  # Stan sesji przechowujący wyznaczoną funkcję (dopiero po udanym kliknięciu 'Rysuj')
  st.session_state.setdefault("has_valid_function", False)
  st.session_state.setdefault("error_message", None)
  st.session_state.setdefault("extra_points", [])
  st.session_state.setdefault("last_mode", MODES[0])

  left_col, right_col = st.columns([1.05, 1.35], gap="large")

  with left_col:
    st.subheader("1. Wybór stanu wyjściowego i parametrów")
    mode = st.radio(
        "Jakie dane posiadasz?",
        MODES,
        index=MODES.index(st.session_state["last_mode"]),
    )

    if mode != st.session_state["last_mode"]:
      st.session_state["last_mode"] = mode
      st.session_state["has_valid_function"] = False
      st.session_state["extra_points"] = []
      st.session_state["error_message"] = (
          f"Zmieniono tryb na '{mode}'. Uzupełnij wymagane pola i kliknij 'Rysuj'."
      )

    raw_inputs = render_inputs_for_mode(mode)

    btn_draw, btn_reset = st.columns(2)
    draw_clicked = btn_draw.button(
        "Rysuj wykres", type="primary", use_container_width=True
    )
    reset_clicked = btn_reset.button(
        "Wyczyść wykres", use_container_width=True
    )

    if reset_clicked:
      st.session_state["has_valid_function"] = False
      st.session_state["extra_points"] = []
      st.session_state["error_message"] = (
          "Wykres wyczyszczono. Uzupełnij parametry i kliknij 'Rysuj'."
      )

    if draw_clicked:
      try:
        a, b, c, extra = solve_from_mode(mode, raw_inputs)
        p = -b / (2 * a)
        q = a * (p**2) + b * p + c

        st.session_state["slider_a"] = float(np.clip(a, -10.0, 10.0))
        st.session_state["slider_p"] = float(np.clip(p, -15.0, 15.0))
        st.session_state["slider_q"] = float(np.clip(q, -15.0, 15.0))
        st.session_state["extra_points"] = extra
        st.session_state["has_valid_function"] = True
        st.session_state["error_message"] = None
      except ValueError as err:
        st.session_state["has_valid_function"] = False
        st.session_state["extra_points"] = []
        st.session_state["error_message"] = str(err)

  with right_col:
    st.subheader("2. Wykres i suwaki parametrów funkcji")

    if not st.session_state["has_valid_function"]:
      msg = (
          st.session_state["error_message"]
          or "Brak kompletnych danych — wykres nie został narysowany."
      )
      st.warning(msg)
      empty_fig = render_empty_figure()
      st.pyplot(empty_fig, clear_figure=True)
      st.info(
          "Suwaki parametrów funkcji (a, p, q) będą aktywne po narysowaniu poprawnego wykresu."
      )
      return

    # Suwaki samej funkcji (a, p, q) — sterują kształtem i położeniem paraboli
    s_col1, s_col2, s_col3 = st.columns(3)
    a_val = s_col1.slider(
        "Parametr a",
        min_value=-10.0,
        max_value=10.0,
        step=0.1,
        key="slider_a",
    )
    p_val = s_col2.slider(
        "Wierzchołek p",
        min_value=-15.0,
        max_value=15.0,
        step=0.1,
        key="slider_p",
    )
    q_val = s_col3.slider(
        "Wierzchołek q",
        min_value=-15.0,
        max_value=15.0,
        step=0.1,
        key="slider_q",
    )

    if np.isclose(a_val, 0.0, atol=1e-15):
      st.error(
          "Parametr 'a' na suwaku wynosi 0 — przesuń suwak parametru 'a', aby uzyskać parabolę."
      )
      empty_fig = render_empty_figure()
      st.pyplot(empty_fig, clear_figure=True)
      return

    b_val = -2 * a_val * p_val
    c_val = a_val * (p_val**2) + q_val

    fig = render_quadratic_figure(
        a_val, b_val, c_val, extra_points=st.session_state["extra_points"]
    )
    st.pyplot(fig, clear_figure=True)

    st.success(
        f"Aktualna funkcja: f(x) = {a_val:.4g}x² + {b_val:.4g}x + {c_val:.4g}  "
        f"|  Wierzchołek W = ({p_val:.2f}, {q_val:.2f})"
    )


if __name__ == "__main__":
  main()