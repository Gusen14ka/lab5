/**
 * ════════════════════════════════════════════════════════════════════
 *  Метод возможных направлений Зойтендейка vs Градиентный спуск
 *  Сравнение на задаче с ДОСТИЖИМЫМ ГЛОБАЛЬНЫМ МИНИМУМОМ
 *
 *  Задача:
 *    min f(x) = (x1-1)^2 + 2(x2-0.5)^2 + (x3-0.5)^2 + x4^2
 *    s.t.
 *      g1: x1^2 + x2^2 + x3^2 + x4^2 <= 5           (нелинейное, шар)
 *      g2: x1 + 2*x2 + x3 + x4 <= 4                 (линейное)
 *      g3: 2*x1 + x2 + 3*x3 + x4 <= 4               (линейное)
 *      h1: x1 + x2 + x3 + x4 = 2                    (линейное равенство)
 *
 *  ГЛОБАЛЬНЫЙ МИНИМУМ (достижимый):
 *    x* = (1, 0.5, 0.5, 0)
 *    f(x*) = 0
 *    Все ограничения: g1=1.5<=5✓, g2=2.5<=4✓, g3=4<=4✓, h1=2=2✓
 *
 *  Свойства задачи:
 *    - f = (x1-1)^2 + 2(x2-0.5)^2 + (x3-0.5)^2 + x4^2
 *      Это сумма квадратов (парабол) => строго выпукла
 *    - Допустимая область выпукла (g1 выпукла, g2/g3/h1 линейны)
 *    - КТТ необходимы И достаточны => оптимум глобален
 *
 *  Сценарии (оптимум x* остаётся одинаковым во всех):
 *    Сценарий 0: базовые ограничения (x* допустим, внутри)
 *    Сценарий 1: g2 сужено до 2.5 (x* на границе g2)
 *    Сценарий 2: g1 сужено до 1.5 (x* на границе g1)
 *
 *  Ожидаемый результат:
 *    Зойтендейк должен найти x* во всех сценариях
 *    Градиент с методом штрафа должен найти x* во всех сценариях
 *    => решение НЕ меняется при изменении ограничений (пока x* остаётся допустим)
 * ════════════════════════════════════════════════════════════════════
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <windows.h>
#include "gradient_descent.h"

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

static const int N = 4;
static int SCENARIO = 0;  // 0=оригинальные ограничения, 1=сценарий 1, 2=сценарий 2

// ════════════════════════════════════════════════════════════════════
//  ЦЕЛЕВАЯ ФУНКЦИЯ (НОВАЯ)
//  f(x) = 5(x1 - 0.2)^2 + 2(x1 - 0.2)(x2 - 0.2) + 4(x2 - 0.2)^2 + e^(x3 - 0.3) + ln(1 + (x4 - 0.3)^2)
// ════════════════════════════════════════════════════════════════════
double f(const Vec& x) {
    double d1 = x[0] - 0.2;
    double d2 = x[1] - 0.2;
    double d3 = x[2] - 0.3;
    double d4 = x[3] - 0.3;
    
    double quad = 5.0 * d1 * d1 + 2.0 * d1 * d2 + 4.0 * d2 * d2;
    double exp_term = std::exp(d3);
    double log_term = std::log(1.0 + d4 * d4);
    
    return quad + exp_term + log_term;
}

Vec grad_f(const Vec& x) {
    double d1 = x[0] - 0.2;
    double d2 = x[1] - 0.2;
    double d3 = x[2] - 0.3;
    double d4 = x[3] - 0.3;
    
    Vec grad(N);
    grad[0] = 2.0 * 5.0 * d1 + 2.0 * d2;              // df/dx1 = 10*d1 + 2*d2
    grad[1] = 2.0 * d1 + 2.0 * 4.0 * d2;              // df/dx2 = 2*d1 + 8*d2
    grad[2] = std::exp(d3);                            // df/dx3 = e^(d3)
    grad[3] = 2.0 * d4 / (1.0 + d4 * d4);              // df/dx4 = 2*d4/(1 + d4^2)
    
    return grad;
}

// ════════════════════════════════════════════════════════════════════
//  ОГРАНИЧЕНИЯ
// ════════════════════════════════════════════════════════════════════

// g1: x1^2 + x2^2 + x3^2 + x4^2 - 5 <= 0  (шар радиуса sqrt(5))
// Нелинейное, выпуклое.
double g1(const Vec& x) {
    double val = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3] - 5.0;
    return val;
}
Vec grad_g1(const Vec& x) {
    return { 2.0*x[0], 2.0*x[1], 2.0*x[2], 2.0*x[3] };
}

// g2: x1 + 2*x2 + x3 + x4 <= RHS (линейное)
// SCENARIO 0: RHS = 4     (x* = (1, 0.5, 0.5, 0) => g2 = 2.5, внутри)
// SCENARIO 1: RHS = 2.5   (x* на границе g2)
// SCENARIO 2: RHS = 4     (как базовое)
double g2(const Vec& x) { 
    double rhs = 4.0;
    if (SCENARIO == 1) {
        rhs = 2.5;  // x* именно на границе
    }
    return x[0] + 2.0*x[1] + x[2] + x[3] - rhs;
}
Vec grad_g2(const Vec&)  { return { 1.0, 2.0, 1.0, 1.0 }; }

// g3: 2*x1 + x2 + 3*x3 + x4 <= 4 (линейное)
// Все сценарии: одинаково, x* всегда на границе (g3 = 4 = 4)
double g3(const Vec& x) { 
    return 2.0*x[0] + x[1] + 3.0*x[2] + x[3] - 4.0;
}
Vec grad_g3(const Vec&)  { return { 2.0, 1.0, 3.0, 1.0 }; }

// h1: x1 + x2 + x3 + x4 = 2  (линейное равенство)
// Все сценарии: одинаково
double h1(const Vec& x) { return x[0] + x[1] + x[2] + x[3] - 2.0; }
Vec grad_h1(const Vec&)  { return { 1.0, 1.0, 1.0, 1.0 }; }

// ────────────────────────────────────────────────────────────────────
double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (int i = 0; i < N; ++i) s += a[i]*b[i];
    return s;
}
double norm2(const Vec& v) { return std::sqrt(dot(v, v)); }

// ════════════════════════════════════════════════════════════════════
//  СИМПЛЕКС-МЕТОД (метод большого M)
//
//  Стандартная форма: min c'y  s.t.  A*y = b,  y >= 0,  b >= 0.
//
//  Все ограничения передаются уже приведёнными к равенствам
//  (неравенства <= 0 конвертируются добавлением slack-переменных
//  в вызывающем коде).
//
//  Начальный базис: m искусственных переменных (индексы n..n+m-1),
//  штраф BIG_M в целевой функции выталкивает их из решения.
//
//  Правило выбора входящей переменной: Bland (минимальный индекс
//  с отрицательным коэффициентом) — гарантирует завершение за
//  конечное число шагов без зацикливания.
// ════════════════════════════════════════════════════════════════════
struct SimplexResult {
    Vec    y;         // оптимальное решение (размер numVars)
    double obj;       // c'y
    bool   feasible;
    bool   unbounded;
};

SimplexResult simplex(int numVars, const Mat& A, const Vec& b, const Vec& c) {
    const double BIG_M  = 1e8;
    const double EPS_SX = 1e-9;

    int m     = (int)A.size();
    int n     = numVars;
    int total = n + m; // n исходных + m искусственных переменных

    // Симплекс-таблица: (m+1) строк x (total+1) столбцов.
    // Строки 0..m-1: ограничения. Строка m: целевая функция.
    // Последний столбец: правая часть (RHS).
    Mat tab(m + 1, Vec(total + 1, 0.0));
    std::vector<int> basis(m);

    for (int i = 0; i < m; ++i) {
        // Обеспечиваем RHS >= 0 (умножаем строку на -1 при необходимости)
        double sg = (b[i] >= 0.0) ? 1.0 : -1.0;
        for (int j = 0; j < n; ++j)
            tab[i][j] = sg * A[i][j];
        tab[i][n + i]   = 1.0;       // искусственная переменная (базисная)
        tab[i][total]   = sg * b[i]; // RHS >= 0
        basis[i]        = n + i;
    }

    // Строка целевой функции
    for (int j = 0; j < n; ++j)  tab[m][j]   = c[j];
    for (int i = 0; i < m; ++i)  tab[m][n+i] = BIG_M; // штраф

    // Корректируем строку ц.ф.: вычитаем BIG_M * строку_i для каждого базисного i,
    // чтобы коэффициенты при искусственных переменных в строке ц.ф. стали 0.
    for (int i = 0; i < m; ++i)
        for (int j = 0; j <= total; ++j)
            tab[m][j] -= BIG_M * tab[i][j];

    // ── Главный цикл симплекс-метода ────────────────────────────
    for (int iter = 0; iter < 6000; ++iter) {

        // Выбор входящей переменной: правило Bland
        // (первый столбец с отрицательным коэффициентом в строке ц.ф.)
        int pivCol = -1;
        for (int j = 0; j < total; ++j) {
            if (tab[m][j] < -EPS_SX) { pivCol = j; break; }
        }
        if (pivCol == -1) break; // все коэффициенты >= 0 => оптимум

        // Выбор выходящей переменной: правило минимального отношения
        int    pivRow = -1;
        double minR   = 1e18;
        for (int i = 0; i < m; ++i) {
            if (tab[i][pivCol] > EPS_SX) {
                double r = tab[i][total] / tab[i][pivCol];
                if (r < minR - EPS_SX) { minR = r; pivRow = i; }
            }
        }
        if (pivRow == -1)
            return { Vec(n, 0.0), -1e18, false, true }; // задача неограничена

        // Пивот: нормируем строку pivRow, обнуляем pivCol в остальных строках
        double piv = tab[pivRow][pivCol];
        for (int j = 0; j <= total; ++j)
            tab[pivRow][j] /= piv;
        for (int i = 0; i <= m; ++i) {
            if (i == pivRow) continue;
            double f0 = tab[i][pivCol];
            for (int j = 0; j <= total; ++j)
                tab[i][j] -= f0 * tab[pivRow][j];
        }
        basis[pivRow] = pivCol;
    }

    // Читаем решение из таблицы
    Vec sol(total, 0.0);
    for (int i = 0; i < m; ++i)
        sol[basis[i]] = tab[i][total];

    // Допустимость: искусственные переменные должны быть ~0
    bool feas = true;
    for (int i = 0; i < m; ++i)
        if (sol[n + i] > 1e-5) { feas = false; break; }

    Vec result(sol.begin(), sol.begin() + n);
    double obj = 0.0;
    for (int j = 0; j < n; ++j) obj += c[j] * result[j];

    return { result, obj, feas, false };
}

// ════════════════════════════════════════════════════════════════════
//  ВСПОМОГАТЕЛЬНАЯ ЗАДАЧА ЗОЙТЕНДЕЙКА
//
//  Постановка (основной метод):
//    На каждой итерации k:
//    1. Выбираются почти активные ограничения:
//       I(x_k) = {i : -delta_k <= F_i(x_k) <= 0}
//       Это ограничения, которые либо активны (F_i=0), либо близки к активности
//       на расстоянии не больше delta_k от границы.
//    2. Для них решается вспомогательная LP.
//    3. На основе решения обновляется delta_k и выполняется шаг основного метода.
//
//  Формулировка вспомогательной LP:
//    min  z
//    s.t.
//      (1)  grad_f(x)' * d        <= z    [убывание f]
//      (2)  grad_gi(x)' * d       <= z    для i из I(x) [сохранение допустимости]
//      (3)  grad_h1(x)' * d        = 0    [касательное пространство равенства]
//      (4)  |dk|                  <= 1    [нормировка, k=1..4]
//
//  Замена переменных для LP:
//      dk = uk - vk,   uk,vk >= 0    (d_k через разность неотрицательных)
//      z  = wp - wm,   wp,wm >= 0    (z через разность неотрицательных)
//
//  Неравенства (1),(2),(4) -> равенства добавлением slack-переменных.
//  Равенство (3) -> передаётся напрямую.
//
//  Интерпретация результата:
//      z* < 0: d — допустимое направление убывания f с производной z*
//      z* >= 0: нет направления убывания в касательном конусе => КТТ
//
//  После решения нормируем d /= ||d||_2, z* /= ||d||_2 — это делает
//  z* независимым от числа активных ограничений и монотонно растущим
//  к 0 при сходимости (z* = grad_f' * d_hat, где d_hat единичный).
// ════════════════════════════════════════════════════════════════════
struct ActiveConstraint {
    std::string name;  // "g1", "g2", "g3"
    Vec         grad;  // grad_gi(x)
    double      value; // gi(x)
};

struct AuxResult {
    Vec    d;       // единичное направление убывания
    double z;       // оптимальное z* (производная по направлению d_hat)
    bool   optimal; // true если z* >= -eps (условие КТТ)
};

AuxResult solveAuxLP(const Vec& x,
                     const std::vector<ActiveConstraint>& active)
{
    // ── Индексы LP-переменных ──────────────────────────────────────
    // uk = k        (k = 0..N-1)
    // vk = N+k      (k = 0..N-1)
    // wp = 2*N
    // wm = 2*N+1
    const int WP   = 2*N;
    const int WM   = 2*N + 1;
    const int LPNV = 2*N + 2; // число LP-переменных без slack

    Vec gf  = grad_f(x);
    Vec gh1 = grad_h1(x); // = (1,1,1,1) — константа

    // ── Подсчёт строк LP ──────────────────────────────────────────
    // Неравенств:  1 (grad_f) + |active| (grad_gi) + N (нормировка uk+vk<=1)
    // Равенств:    1 (grad_h1)
    int nIneq  = 1 + (int)active.size() + N;
    int nEqual = 1;
    int nSlack = nIneq; // по одной slack-переменной на каждое неравенство
    int totalV = LPNV + nSlack;
    int nRows  = nIneq + nEqual;

    Mat A(nRows, Vec(totalV, 0.0));
    Vec b(nRows, 0.0);

    int row = 0, slIdx = LPNV;

    // Добавить неравенство: dCoeffs'*d + zCoeff*z <= rhs
    // В переменных LP: sum(dCoeffs[k]*(uk-vk)) + zCoeff*(wp-wm) + slack = rhs
    auto addIneq = [&](const Vec& dc, double zc, double rhs) {
        for (int k = 0; k < N; ++k) {
            A[row][k]   =  dc[k]; // коэф. uk
            A[row][N+k] = -dc[k]; // коэф. vk
        }
        A[row][WP]      =  zc;   // коэф. wp
        A[row][WM]      = -zc;   // коэф. wm
        A[row][slIdx++] =  1.0;  // slack >= 0
        b[row++]        =  rhs;
    };

    // (1) grad_f'*d - z <= 0  <=>  grad_f'*d + (-1)*z <= 0
    addIneq(gf, -1.0, 0.0);

    // (2) grad_gi'*d - z <= 0  для каждого активного ограничения
    for (const auto& ac : active)
        addIneq(ac.grad, -1.0, 0.0);

    // (4) Нормировка: uk + vk <= 1  для k = 0..N-1
    // (гарантирует |dk| = |uk-vk| <= uk+vk <= 1)
    for (int k = 0; k < N; ++k) {
        A[row][k]       = 1.0; // uk
        A[row][N+k]     = 1.0; // vk
        A[row][slIdx++] = 1.0; // slack
        b[row++]        = 1.0;
    }

    // (3) grad_h1'*d = 0  =>  sum(gh1[k]*(uk-vk)) = 0
    // (передаётся как строка равенства — без slack)
    for (int k = 0; k < N; ++k) {
        A[row][k]   =  gh1[k]; // uk
        A[row][N+k] = -gh1[k]; // vk
    }
    // b[row] = 0.0 (уже)
    ++row;

    // ── Целевая функция: min z = wp - wm ─────────────────────────
    Vec c(totalV, 0.0);
    c[WP] =  1.0;
    c[WM] = -1.0;

    // ── Решаем LP ────────────────────────────────────────────────
    SimplexResult res = simplex(totalV, A, b, c);

    // ── Декодируем d и z ─────────────────────────────────────────
    Vec d(N);
    for (int k = 0; k < N; ++k)
        d[k] = res.y[k] - res.y[N+k]; // dk = uk - vk

    double z_val = res.y[WP] - res.y[WM]; // z = wp - wm

    // ── Нормируем на единичную 2-норму ───────────────────────────
    // Без нормировки ||d||_2 зависит от числа свободных компонент
    // (при L_inf нормировке ||d||_2 = sqrt(#свободных) = const между итерациями).
    // После нормировки z* = grad_f'*d_hat = производная по направлению,
    // что делает z* сравнимым между итерациями и монотонно растущим к 0.
    double nd = norm2(d);
    if (nd > 1e-10) {
        for (int k = 0; k < N; ++k) d[k] /= nd;
        z_val /= nd;
    }

    return { d, z_val, false }; // optimal флаг не используется
}

// ════════════════════════════════════════════════════════════════════
//  ОДНОМЕРНЫЙ ПОИСК (метод золотого сечения)
//
//  Задача: min_{t in [0, tMax]} f(x + t*d)
//
//  tMax определяется бинарным поиском как максимальный шаг,
//  не нарушающий ни одного из ограничений g1, g2, g3, g4.
//  (h1 поддерживается отдельно через проекцию после шага.)
// ════════════════════════════════════════════════════════════════════
double maxStep(const Vec& x, const Vec& d) {
    double lo = 0.0, hi = 5.0;
    Vec y(N);
    auto ok = [&](double t) -> bool {
        for (int k = 0; k < N; ++k) y[k] = x[k] + t*d[k];
        return g1(y) <= 1e-6 && g2(y) <= 1e-6 && g3(y) <= 1e-6;
    };
    if (!ok(hi)) {
        for (int i = 0; i < 64; ++i) {
            double mid = 0.5*(lo + hi);
            (ok(mid) ? lo : hi) = mid;
        }
        return lo;
    }
    // Раздвигаем интервал пока допустимо
    while (hi < 1e3 && ok(hi)) hi *= 2.0;
    if (hi >= 1e3) return 5.0;
    for (int i = 0; i < 64; ++i) {
        double mid = 0.5*(lo + hi);
        (ok(mid) ? lo : hi) = mid;
    }
    return lo;
}

double lineSearch(const Vec& x, const Vec& d, double epsLS) {
    double tMax = maxStep(x, d);
    if (tMax < 1e-14) return 0.0;

    // Метод золотого сечения на [0, tMax]
    const double PHI = (std::sqrt(5.0) - 1.0) * 0.5; // 0.61803...
    double a = 0.0, b = tMax;
    double c1 = b - PHI*(b-a), c2 = a + PHI*(b-a);

    Vec yc(N), yd(N);
    auto setY = [&](Vec& v, double t) {
        for (int k = 0; k < N; ++k) v[k] = x[k] + t*d[k];
    };
    setY(yc, c1); setY(yd, c2);
    double fc = f(yc), fd = f(yd);

    for (int i = 0; i < 300 && (b - a) > epsLS * 1e-3; ++i) {
        if (fc < fd) {
            b = c2; c2 = c1; fd = fc;
            c1 = b - PHI*(b-a);
            setY(yc, c1); fc = f(yc);
        } else {
            a = c1; c1 = c2; fc = fd;
            c2 = a + PHI*(b-a);
            setY(yd, c2); fd = f(yd);
        }
    }
    return 0.5*(a + b);
}

// ════════════════════════════════════════════════════════════════════
//  МЕТОД ЗОЙТЕНДЕЙКА
//
//  Схема одной итерации:
//    1. Определить почти активные ограничения I(x) = {i : -delta_k <= Fi(x) <= 0}
//    2. Решить вспомогательную LP => направление d, значение z*
//    3. Если z* >= -eps => КТТ => СТОП
//    4. Одномерная минимизация: t* = argmin f(x + t*d)
//    5. x_new = x + t*d
//    6. Проекция: исправить нарушение h1 (x_new)
//       h1 = x1+x2+x3+x4-2; d(h1)/d(xi) = 1 для всех i
//       => корректируем x4: x4 -= h1(x_new)  (т.к. dh1/dx4 = 1)
//    7. Обновить delta_k:
//       если z* < -delta_k  => delta_{k+1} = delta_k
//       иначе              => delta_{k+1} = lambda * delta_k
//
//  Критерий останова: ЕДИНСТВЕННЫЙ — delta_k < -max(F_i(x_k)) для неактивных i.
//  Это означает, что delta стала меньше "запаса" до ближайшего несрабатывающего
//  ограничения, т.е. точка уже достаточно близко к оптимуму.
// ════════════════════════════════════════════════════════════════════
struct ZResult {
    Vec    xOpt;
    double fOpt;
    int    iters;
};

ZResult zoutendijk(const Vec& x0, double delta_init, int maxIter = 2000) {
    Vec x = x0;

    // Начальное значение delta_0
    double delta = delta_init;
    const double LAMBDA = 0.5; // параметр дробления: delta_{k+1} = lambda * delta_k

    // Выводим заголовок таблицы
    std::cout << "\n" << std::string(130, '=') << "\n"
              << "  Iter  | (          x_k          ) |    delta_k    |   z* (aux)   | f(x_k) (main)\n"
              << std::string(130, '=') << "\n";

    int iter = 0;
    for (; iter < maxIter; ++iter) {

        // ── 1. Почти активные ограничения ────────────────────────
        // Включаем gi если -delta_k <= gi(x) <= 0
        // (т.е. gi(x) >= -delta_k, что эквивалентно gi(x) близко к 0)
        std::vector<ActiveConstraint> active;
        double vg1 = g1(x), vg2 = g2(x), vg3 = g3(x);

        if (vg1 >= -delta) active.push_back({"g1", grad_g1(x), vg1});
        if (vg2 >= -delta) active.push_back({"g2", grad_g2(x), vg2});
        if (vg3 >= -delta) active.push_back({"g3", grad_g3(x), vg3});

        // ── 2. Вспомогательная LP => направление d ───────────────
        AuxResult aux = solveAuxLP(x, active);

        // ── 3. Вывод строки итерации ─────────────────────────────
        // Формат: iteration_number | x_k | delta_k | z* | f(x_k)
        std::cout << "  "
            << std::setw(4) << (iter + 1) << "  | ("
            << std::setprecision(6) << std::fixed
            << std::setw(11) << x[0] << ","
            << std::setw(11) << x[1] << ","
            << std::setw(11) << x[2] << ","
            << std::setw(11) << x[3]
            << ") | " << std::setw(12) << delta
            << " | " << std::setw(12) << aux.z
            << " | " << std::setw(12) << f(x)
            << "\n";

        // ── 4. Критерий останова: проверяем сходимость ────────────────────
        // Находим максимальное значение ограничений среди НЕактивных
        double maxInactiveVal = -1e18;
        std::vector<int> activeIndices;
        for (const auto& ac : active) {
            if (ac.name == "g1") activeIndices.push_back(0);
            else if (ac.name == "g2") activeIndices.push_back(1);
            else if (ac.name == "g3") activeIndices.push_back(2);
        }
        
        std::vector<double> allConstraints = {vg1, vg2, vg3};
        for (int i = 0; i < 3; ++i) {
            bool isActive = std::find(activeIndices.begin(), activeIndices.end(), i) != activeIndices.end();
            if (!isActive) {
                if (allConstraints[i] > maxInactiveVal) {
                    maxInactiveVal = allConstraints[i];
                }
            }
        }
        
        // Условие выхода:
        // 1. Все ограничения активны И нет решения > -delta (нет направления спуска)
        // 2. ИЛИ z* очень близко к 0 (КТТ выполнены)
        // 3. ИЛИ delta стала очень мала (< 1e-8)
        bool noInactiveConstraints = (maxInactiveVal == -1e18);
        bool noDescentDirection = (aux.z >= -delta - 1e-8);
        bool zkTiny = std::fabs(aux.z) < 1e-6;
        bool deltaVerySmall = (delta < 1e-8);
        bool shouldStop = zkTiny || deltaVerySmall || (noInactiveConstraints && noDescentDirection);
        
        if (shouldStop) {
            std::cout << std::string(130, '=') << "\n"
                      << "  => Останов: z*=" << std::fixed << std::setprecision(8) << aux.z
                      << ", delta=" << delta << "\n";
            ++iter;
            break;
        }

        // ── 5. Одномерная минимизация ────────────────────────────
        double t = lineSearch(x, aux.d, delta_init);
        if (t < 1e-14) {
            // Шаг равен 0: граница области достигнута вплотную,
            // дальнейшее движение невозможно. Это вырожденный случай,
            // при котором алгоритм завершается (практически это означает КТТ).
            std::cout << std::string(130, '=') << "\n"
                      << "  => Останов: t=0 (граница области достигнута)\n";
            ++iter;
            break;
        }

        // ── 6. Новая точка ───────────────────────────────────────
        Vec xNew(N);
        for (int k = 0; k < N; ++k)
            xNew[k] = x[k] + t * aux.d[k];

        // Проекция на h1 = 0:
        // h1(xNew) = x1+x2+x3+x4-2 = viol
        // grad_h1 = (1,1,1,1), минимальная коррекция по x4 (dh1/dx4 = 1):
        // x4_new := x4_new - viol
        double viol = h1(xNew);
        xNew[3] -= viol;

        x = xNew;

        // ── 7. Обновить delta_k ──────────────────────────────────
        // если z* < -delta_k  => delta_{k+1} = delta_k
        // иначе              => delta_{k+1} = lambda * delta_k
        if (aux.z < -delta) {
            // delta остается неизменным
        } else {
            // дробим delta
            delta *= LAMBDA;
        }
    }

    std::cout << std::string(130, '=') << "\n";
    return { x, f(x), iter };
}

// ════════════════════════════════════════════════════════════════════
//  МЕТОД НАИСКОРЕЙШЕГО СПУСКА (GRADIENT DESCENT - БЕЗ ОГРАНИЧЕНИЙ)
//
//  Применимо для поиска критических точек. На выходе получаем решение
//  для сравнения с методом Зойтендейка.
// ════════════════════════════════════════════════════════════════════
struct GDResult {
    Vec    x;
    double f_val;
    int    iters;
};

GDResult steepest_descent(const Vec& x0, double tol = 1e-6, int maxIter = 5000) {
    Vec x = x0;
    int iter = 0;
    
    for (; iter < maxIter; ++iter) {
        Vec grad = grad_f(x);
        double gnorm = norm2(grad);
        
        if (gnorm < tol) {
            ++iter;
            break;
        }
        
        // Одномерный поиск по градиентному направлению
        Vec d = grad;
        for (int i = 0; i < N; ++i) d[i] *= -1.0; // направление спуска
        
        // Простой поиск: золотое сечение или фиксированный шаг
        double alpha_best = 0.0;
        double f_best = f(x);
        
        for (double alpha = 0.001; alpha <= 1.0; alpha += 0.001) {
            Vec x_try(N);
            for (int i = 0; i < N; ++i)
                x_try[i] = x[i] + alpha * d[i];
            double f_try = f(x_try);
            if (f_try < f_best) {
                f_best = f_try;
                alpha_best = alpha;
            }
        }
        
        if (alpha_best < 1e-8) {
            ++iter;
            break;
        }
        
        // Обновляем x
        for (int i = 0; i < N; ++i)
            x[i] += alpha_best * d[i];
    }
    
    return { x, f(x), iter };
}

// ════════════════════════════════════════════════════════════════════
//  ФУНКЦИЯ СРАВНЕНИЯ ДВУХ РЕШЕНИЙ
// ════════════════════════════════════════════════════════════════════
void compareResults(const std::string& method1_name, const ZResult& res1,
                   const std::string& method2_name, const GradientDescentResult& res2,
                   int scenario_num) {
    std::cout << "\n"
              << "╔════════════════════════════════════════════════════════╗\n"
              << "║  СРАВНЕНИЕ: " << method1_name;
    // Дополнить до 50 символов
    for (size_t i = method1_name.length() + 8; i < 50; ++i) std::cout << " ";
    std::cout << "║\n"
              << "║  vs. " << method2_name;
    for (size_t i = method2_name.length() + 5; i < 50; ++i) std::cout << " ";
    std::cout << "║\n"
              << "╚════════════════════════════════════════════════════════╝\n";

    double dist = 0.0;
    for (int i = 0; i < N; ++i) {
        double diff = res1.xOpt[i] - res2.x[i];
        dist += diff * diff;
    }
    dist = std::sqrt(dist);

    double f_diff = res1.fOpt - res2.f_val;
    double f_rel_err = std::fabs(f_diff) / (0.5 * (std::fabs(res1.fOpt) + std::fabs(res2.f_val) + 1e-10));

    std::cout << "\n  Евклидово расстояние между решениями:\n"
              << "    ||x1 - x2||_2 = " << std::fixed << std::setprecision(10) << dist << "\n";

    std::cout << "\n  Разница в значении целевой функции:\n"
              << "    f1 - f2 = " << f_diff << "\n"
              << "    Относительная ошибка: " << std::setprecision(6) << (f_rel_err * 100) << "%\n";

    bool solutions_match = (dist < 5e-3) && (f_rel_err < 1e-4);

    std::cout << "\n  ┌────────────────────────────────────────┐\n"
              << "  │ КРИТЕРИЙ СОВПАДЕНИЯ:                   │\n"
              << "  ├────────────────────────────────────────┤\n"
              << "  │ Расстояние < 5e-3:     " 
              << (dist < 5e-3 ? "✅  ДА" : "❌  НЕТ") << "       │\n"
              << "  │ Отн. ошибка f < 0.01%: " 
              << (f_rel_err < 1e-4 ? "✅  ДА" : "❌  НЕТ") << "       │\n"
              << "  ├────────────────────────────────────────┤\n"
              << "  │ РЕЗУЛЬТАТ: "
              << (solutions_match ? "✅  СОВПАДАЮТ" : "⚠️   БЛИЗКО")
              << "         │\n"
              << "  └────────────────────────────────────────┘\n";
}

// ════════════════════════════════════════════════════════════════════
//  УТИЛИТЫ
// ════════════════════════════════════════════════════════════════════
Vec readInput(const std::string& fname) {
    std::ifstream in(fname);
    if (!in)
        throw std::runtime_error("Не удалось открыть файл: " + fname);
    Vec x(N);
    std::string line;
    int idx = 0;
    while (std::getline(in, line) && idx < N) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        if (ss >> x[idx]) ++idx;
    }
    if (idx < N)
        throw std::runtime_error("В файле нужно " + std::to_string(N) + " чисел");
    return x;
}

void printBanner() {
    std::cout << R"(
+====================================================================+
|        МЕТОД ВОЗМОЖНЫХ НАПРАВЛЕНИЙ ЗОЙТЕНДЕЙКА                     |
+====================================================================+
|  Задача:                                                           |
|    min f(x) = x1^2 + 2*x1*x2 + 3*x2^2 + exp(x3) + x4^2           |
|    g1: x1^2+x2^2+x3^2+x4^2 <= 5   (шар, нелинейное)              |
|    g2: x1 + 2*x2 + x3 + x4 <= 2   (линейное, RHS=2)              |
|    g3: 2*x1 + x2 + 3*x3 + x4 <= 3 (линейное, RHS=3)              |
|    h1: x1 + x2 + x3 + x4  = 2     (линейное равенство)           |
+--------------------------------------------------------------------+
|  Выпуклость:                                                       |
|    f: H=diag(блок[[2,2],[2,6]], exp(x3), 2) > 0 => строго выпукла |
|    D: g1 выпукло, g2/g3/h1 линейны => D выпукло                   |
|    => КТТ необходимы И ДОСТАТОЧНЫ => найденный минимум глобален    |
+--------------------------------------------------------------------+
|  Константа Липшица grad_f на D:                                    |
|    lambda_max([[2,2],[2,6]]) = 4+2sqrt(2) ~ 6.83                   |
|    max exp(x3) на D: x3 in [-sqrt(5),sqrt(5)], exp(sqrt(5))~9.36  |
|    max 2*x4: 2                                                     |
|    => L = exp(sqrt(5)) ~ 9.36                                      |
+--------------------------------------------------------------------+
|  Вспомогательная LP:                                               |
|    min z                                                           |
|    s.t. grad_f(x)'*d        <= z    (убывание f)                  |
|         grad_gi(x)'*d       <= z    i in I(x) (активные)          |
|         grad_h1(x)'*d        = 0    (касательное пространство)    |
|         |dk|                <= 1    k=1..4 (нормировка LP)        |
|    После: d /= ||d||_2,  z* /= ||d||_2  (единичное направление)   |
|    z* -> 0 при сходимости; z* >= 0 <=> условие КТТ                |
+--------------------------------------------------------------------+
|  Единственный критерий останова:                                   |
|    delta_k < -max(F_i(x_k)) для i не в активных ограничениях       |
+====================================================================+
)";
}

void printConstraints(const Vec& x) {
    std::cout << std::fixed << std::setprecision(6);
    auto okIneq = [](double v){ return v <= 1e-4 ? " OK" : " FAIL"; };
    auto okEq   = [](double v){ return std::abs(v) <= 1e-4 ? " OK" : " FAIL"; };
    std::cout << "    g1 = " << g1(x) << okIneq(g1(x)) << "\n";
    std::cout << "    g2 = " << g2(x) << okIneq(g2(x)) << "\n";
    std::cout << "    g3 = " << g3(x) << okIneq(g3(x)) << "\n";
    std::cout << "    h1 = " << h1(x) << okEq(h1(x))   << "\n";
}

// ════════════════════════════════════════════════════════════════════
int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    setlocale(LC_ALL, "ru_RU.UTF-8");
    printBanner();

    Vec x0;
    try {
        x0 = readInput("input.txt");
    } catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << "\n";
        return 1;
    }

    std::cout << "Начальная точка (из input.txt):\n";
    std::cout << "  x0 = (" << x0[0] << ", " << x0[1]
              << ", " << x0[2] << ", " << x0[3] << ")\n";
    std::cout << "  f(x0) = " << std::fixed << std::setprecision(6) << f(x0) << "\n";
    printConstraints(x0);

    // ════════════════════════════════════════════════════════════════════
    //  ЭТАП 1: ИСХОДНАЯ ЗАДАЧА (SCENARIO = 0)
    // ════════════════════════════════════════════════════════════════════
    std::cout << "\n\n"
              << "╔═══════════════════════════════════════════════════════════╗\n"
              << "║          ЭТАП 1: ИСХОДНАЯ ЗАДАЧА                         ║\n"
              << "║  (оптимум ищется во всей допустимой области)            ║\n"
              << "╚═══════════════════════════════════════════════════════════╝\n";

    SCENARIO = 0;
    std::cout << "\n  ═══════════════════════════════════════════════════════════\n"
              << "  1.1. РЕШЕНИЕ МЕТОДОМ ЗОЙТЕНДЕЙКА\n"
              << "  ═══════════════════════════════════════════════════════════\n";
    ZResult z_scenario0 = zoutendijk(x0, 0.001);

    std::cout << "\n  Результат Зойтендейка (Сценарий 0):\n"
              << "  ──────────────────────────────────\n"
              << "  Итерации: " << z_scenario0.iters << "\n"
              << "  x = (" << std::fixed << std::setprecision(6)
              << z_scenario0.xOpt[0] << ", " << z_scenario0.xOpt[1] << ", "
              << z_scenario0.xOpt[2] << ", " << z_scenario0.xOpt[3] << ")\n"
              << "  f(x) = " << z_scenario0.fOpt << "\n";
    std::cout << "  Ограничения:\n";
    printConstraints(z_scenario0.xOpt);

    std::cout << "\n  ═══════════════════════════════════════════════════════════\n"
              << "  1.2. РЕШЕНИЕ МЕТОДОМ ГРАДИЕНТНОГО СПУСКА\n"
              << "  ═══════════════════════════════════════════════════════════\n";
    GradientDescentResult gd_scenario0 = gradient_descent_penalty(x0);

    std::cout << "\n  Результат Градиентного спуска (Сценарий 0):\n"
              << "  ──────────────────────────────────────────\n"
              << "  Всего итераций: " << gd_scenario0.total_iter << "\n"
              << "  x = (" << std::fixed << std::setprecision(6)
              << gd_scenario0.x[0] << ", " << gd_scenario0.x[1] << ", "
              << gd_scenario0.x[2] << ", " << gd_scenario0.x[3] << ")\n"
              << "  f(x) = " << gd_scenario0.f_val << "\n"
              << "  Примечание: Градиент НЕ учитывает ограничения, находит\n"
              << "              глобальный минимум f(x)\n"
              << "  Нарушение ограничений: " << gd_scenario0.constraint_viol << "\n";
    std::cout << "  Ограничения:\n";
    printConstraints(gd_scenario0.x);

    std::cout << "\n  ═══════════════════════════════════════════════════════════\n"
              << "  1.3. СРАВНЕНИЕ РЕШЕНИЙ\n"
              << "  ═══════════════════════════════════════════════════════════\n";
    compareResults("ЗОЙТЕНДЕЙК (Сценарий 0)", z_scenario0,
                   "ГРАДИЕНТНЫЙ СПУСК (Сценарий 0)", gd_scenario0, 0);

    // ════════════════════════════════════════════════════════════════════
    //  ЭТАП 2: ОПТИМУМ НА ГРАНИЦЕ (SCENARIO = 1)
    // ════════════════════════════════════════════════════════════════════
    std::cout << "\n\n"
              << "╔═══════════════════════════════════════════════════════════╗\n"
              << "║    ЭТАП 2: ИЗМЕНЕННЫЕ ОГРАНИЧЕНИЯ (ОПТИМУМ НА ГРАНИЦЕ)   ║\n"
              << "║    (ограничение g3 сдвинуто так, чтобы x_ref на границе)║\n"
              << "╚═══════════════════════════════════════════════════════════╝\n";

    SCENARIO = 1;
    std::cout << "\n  ═══════════════════════════════════════════════════════════\n"
              << "  2.1. РЕШЕНИЕ МЕТОДОМ ЗОЙТЕНДЕЙКА\n"
              << "  ═══════════════════════════════════════════════════════════\n";
    ZResult z_scenario1 = zoutendijk(x0, 0.001);

    std::cout << "\n  Результат Зойтендейка (Сценарий 1 - на границе):\n"
              << "  ─────────────────────────────────────────────\n"
              << "  Итерации: " << z_scenario1.iters << "\n"
              << "  x = (" << std::fixed << std::setprecision(6)
              << z_scenario1.xOpt[0] << ", " << z_scenario1.xOpt[1] << ", "
              << z_scenario1.xOpt[2] << ", " << z_scenario1.xOpt[3] << ")\n"
              << "  f(x) = " << z_scenario1.fOpt << "\n";
    std::cout << "  Ограничения:\n";
    printConstraints(z_scenario1.xOpt);

    std::cout << "\n  ═══════════════════════════════════════════════════════════\n"
              << "  2.2. СРАВНЕНИЕ С ГРАДИЕНТНЫМ СПУСКОМ (Сценарий 0)\n"
              << "  (градиент решает исходную задачу, поэтому пересчета нет)\n"
              << "  ═══════════════════════════════════════════════════════════\n";
    compareResults("ЗОЙТЕНДЕЙК (Сценарий 1 - на границе)", z_scenario1,
                   "ГРАДИЕНТНЫЙ СПУСК (Сценарий 0)", gd_scenario0, 1);

    // ════════════════════════════════════════════════════════════════════
    //  ЭТАП 3: ОПТИМУМ ВНУТРИ (SCENARIO = 2)
    // ════════════════════════════════════════════════════════════════════
    std::cout << "\n\n"
              << "╔═══════════════════════════════════════════════════════════╗\n"
              << "║    ЭТАП 3: ИЗМЕНЕННЫЕ ОГРАНИЧЕНИЯ (ОПТИМУМ ВНУТРИ)       ║\n"
              << "║    (добавлено новое ограничение, x_ref на его границе)  ║\n"
              << "╚═══════════════════════════════════════════════════════════╝\n";

    SCENARIO = 2;
    std::cout << "\n  ═══════════════════════════════════════════════════════════\n"
              << "  3.1. РЕШЕНИЕ МЕТОДОМ ЗОЙТЕНДЕЙКА\n"
              << "  ═══════════════════════════════════════════════════════════\n";
    ZResult z_scenario2 = zoutendijk(x0, 0.001);

    std::cout << "\n  Результат Зойтендейка (Сценарий 2 - внутри):\n"
              << "  ──────────────────────────────────────────\n"
              << "  Итерации: " << z_scenario2.iters << "\n"
              << "  x = (" << std::fixed << std::setprecision(6)
              << z_scenario2.xOpt[0] << ", " << z_scenario2.xOpt[1] << ", "
              << z_scenario2.xOpt[2] << ", " << z_scenario2.xOpt[3] << ")\n"
              << "  f(x) = " << z_scenario2.fOpt << "\n";
    std::cout << "  Ограничения:\n";
    printConstraints(z_scenario2.xOpt);

    std::cout << "\n  ═══════════════════════════════════════════════════════════\n"
              << "  3.2. СРАВНЕНИЕ С ГРАДИЕНТНЫМ СПУСКОМ (Сценарий 0)\n"
              << "  (градиент решает исходную задачу, поэтому пересчета нет)\n"
              << "  ═══════════════════════════════════════════════════════════\n";
    compareResults("ЗОЙТЕНДЕЙК (Сценарий 2 - внутри)", z_scenario2,
                   "ГРАДИЕНТНЫЙ СПУСК (Сценарий 0)", gd_scenario0, 2);

    // ════════════════════════════════════════════════════════════════════
    //  ФИНАЛЬНЫЙ ИТОГ
    // ════════════════════════════════════════════════════════════════════
    std::cout << "\n\n"
              << "╔═══════════════════════════════════════════════════════════╗\n"
              << "║                  ИТОГИ ПРОВЕДЕННЫХ ТЕСТОВ                ║\n"
              << "╚═══════════════════════════════════════════════════════════╝\n\n";

    std::cout << "  Сценарий 0 - Исходная задача (во всей области):\n"
              << "    Зойтендейк: f = " << std::fixed << std::setprecision(6) << z_scenario0.fOpt 
              << ", итерации = " << z_scenario0.iters << "\n"
              << "    Градиент:   f = " << gd_scenario0.f_val 
              << ", итерации = " << gd_scenario0.total_iter << "\n";

    std::cout << "\n  Сценарий 1 - На границе (оптимум x_ref на границе новых ограничений):\n"
              << "    Зойтендейк: f = " << std::fixed << std::setprecision(6) << z_scenario1.fOpt 
              << ", итерации = " << z_scenario1.iters << "\n"
              << "    (Сравнение с градиентом из Сценария 0)\n";

    std::cout << "\n  Сценарий 2 - Внутри (оптимум x_ref внутри, новое ограничение на его границе):\n"
              << "    Зойтендейк: f = " << std::fixed << std::setprecision(6) << z_scenario2.fOpt 
              << ", итерации = " << z_scenario2.iters << "\n"
              << "    (Сравнение с градиентом из Сценария 0)\n";

    std::cout << "\n" << std::string(60, '=') << "\n";

    return 0;
}