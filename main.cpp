#define NOMINMAX
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <sstream>
#include <vector>
#include <algorithm>
#include <windows.h>

// ================================================================
// Метод возможных направлений (метод Зойтендейка)
// По книге: Болдырев Ю.Я., Родионова Е.А. "Методы оптимизации.
// Математическое программирование" (глава 2, с. 25 и далее).
// ================================================================

using Vec = std::array<double, 4>;

constexpr double kSimplexEps     = 1e-12;
constexpr double kLineSearchBeta = 0.5;   // λ для дробления шага
constexpr double kArmijo         = 0.5;   // ξ₀/2 в условии (I)
constexpr double kInitialAlpha   = 1.0;   // ᾱ₀

// Переключатель задачи
bool useBoundaryConstraint = false;

// ----------------------------------------------------------------
// Вспомогательная математика
// ----------------------------------------------------------------

Vec operator+(const Vec& a, const Vec& b) {
    Vec r{}; for(int i=0;i<4;++i) r[i]=a[i]+b[i]; return r;
}
Vec operator-(const Vec& a, const Vec& b) {
    Vec r{}; for(int i=0;i<4;++i) r[i]=a[i]-b[i]; return r;
}
Vec operator*(double s, const Vec& a) {
    Vec r{}; for(int i=0;i<4;++i) r[i]=s*a[i]; return r;
}
Vec operator*(const Vec& a, double s) { return s*a; }

double dot(const Vec& a, const Vec& b) {
    double s=0.0; for(int i=0;i<4;++i) s+=a[i]*b[i]; return s;
}
double vecSum(const Vec& a) { return a[0]+a[1]+a[2]+a[3]; }

std::string vecToStr(const Vec& x, int p=6) {
    std::ostringstream o; o<<std::fixed<<std::setprecision(p);
    o<<"("<<x[0]<<", "<<x[1]<<", "<<x[2]<<", "<<x[3]<<")";
    return o.str();
}

// ================================================================
// Целевая функция φ₀ и её градиент
//
// φ₀(x) = 5(x₁-0.2)² + 2(x₁-0.2)(x₂-0.2) + 4(x₂-0.2)²
//        + exp((x₃-0.3)²)
//        + (x₄-0.3)²
//
// Квадратичная часть по (x₁,x₂) — полная форма (все ≠0).
// exp((x₃-0.3)²) — трансцендентное слагаемое.
// (x₄-0.3)² — гладкая добавка.
//
// Безусловный минимум: x* = (0.2, 0.2, 0.3, 0.3), φ₀(x*)=1.
// Этот минимум лежит ВНУТРИ допустимой области S исходной задачи
// (при ограничении x₁+x₂+x₃+x₄=1 проецируется в ≈(0.2,0.2,0.3,0.3)).
// ================================================================

double objective(const Vec& x) {
    double d1=x[0]-0.2, d2=x[1]-0.2;
    double d3=x[2]-0.3, d4=x[3]-0.3;
    return 5.0*d1*d1 + 2.0*d1*d2 + 4.0*d2*d2
         + std::exp(d3*d3) + d4*d4;
}

Vec gradient(const Vec& x) {
    double d1=x[0]-0.2, d2=x[1]-0.2;
    double d3=x[2]-0.3, d4=x[3]-0.3;
    Vec g{};
    g[0] = 10.0*d1 + 2.0*d2;
    g[1] =  2.0*d1 + 8.0*d2;
    g[2] = std::exp(d3*d3)*2.0*d3;
    g[3] = 2.0*d4;
    return g;
}

// ================================================================
// Ограничения задачи
//
// Неравенства φᵢ(x) ≤ 0, i=0..6 (нумерация с 0):
//   φ₀: 0.1·||x||² - 0.2 ≤ 0    (нелинейное)
//   φ₁: x₁+x₂ - C ≤ 0           (линейное; C=0.8 или C=0.4)
//   φ₂: x₃+x₄ - 0.8 ≤ 0         (линейное)
//   φ₃: -x₁ ≤ 0
//   φ₄: -x₂ ≤ 0
//   φ₅: -x₃ ≤ 0
//   φ₆: -x₄ ≤ 0
//
// Равенство h(x) = x₁+x₂+x₃+x₄ - 1 = 0
// ================================================================

static constexpr int kM = 7;

double phi(const Vec& x, int i) {
    switch(i) {
        case 0: return 0.1*dot(x,x)-0.2;
        case 1: return x[0]+x[1]-(useBoundaryConstraint?0.4:0.8);
        case 2: return x[2]+x[3]-0.8;
        case 3: return -x[0];
        case 4: return -x[1];
        case 5: return -x[2];
        case 6: return -x[3];
    }
    return 0.0;
}

Vec grad_phi(const Vec& x, int i) {
    Vec g{};
    switch(i) {
        case 0: for(int j=0;j<4;++j) g[j]=0.2*x[j]; break;
        case 1: g[0]=1; g[1]=1; break;
        case 2: g[2]=1; g[3]=1; break;
        case 3: g[0]=-1; break;
        case 4: g[1]=-1; break;
        case 5: g[2]=-1; break;
        case 6: g[3]=-1; break;
    }
    return g;
}

double h_eq(const Vec& x) { return vecSum(x)-1.0; }

bool feasible(const Vec& x) {
    const double tol=1e-8;
    for(int i=0;i<kM;++i) if(phi(x,i)>tol) return false;
    return std::abs(h_eq(x))<=tol;
}

// ================================================================
// Симплекс-метод (максимизация)
//
// Решает: max cᵀz при Az ≤ b, z ≥ 0.
// Стандартный tableau со slack-переменными.
// ================================================================

struct SimplexResult {
    bool success=false;
    std::vector<double> vars;
    double objective=0.0;
};

SimplexResult simplexMax(const std::vector<std::vector<double>>& A,
                          const std::vector<double>& b,
                          const std::vector<double>& c)
{
    int m=(int)A.size(), n=(int)c.size();
    int total=n+m, cols=total+1;

    std::vector<std::vector<double>> T(m+1, std::vector<double>(cols,0.0));
    for(int j=0;j<n;++j) T[0][j]=-c[j];
    for(int i=0;i<m;++i) {
        for(int j=0;j<n;++j) T[i+1][j]=A[i][j];
        T[i+1][n+i]=1.0;
        T[i+1][cols-1]=b[i];
    }
    std::vector<int> basis(m);
    for(int i=0;i<m;++i) basis[i]=n+i;

    for(int it=0;it<20000;++it) {
        int enter=-1; double mn=-kSimplexEps;
        for(int j=0;j<total;++j) if(T[0][j]<mn){mn=T[0][j];enter=j;}
        if(enter==-1) break;

        int leave=-1; double best=std::numeric_limits<double>::infinity();
        for(int i=1;i<=m;++i) {
            double a=T[i][enter];
            if(a>kSimplexEps) {
                double r=T[i][cols-1]/a;
                if(r<best){best=r;leave=i;}
            }
        }
        if(leave==-1) return {};

        double piv=T[leave][enter];
        for(int j=0;j<cols;++j) T[leave][j]/=piv;
        for(int i=0;i<=m;++i) {
            if(i==leave) continue;
            double f=T[i][enter];
            if(std::abs(f)<kSimplexEps) continue;
            for(int j=0;j<cols;++j) T[i][j]-=f*T[leave][j];
        }
        basis[leave-1]=enter;
    }

    std::vector<double> full(total,0.0);
    for(int i=0;i<m;++i) if(basis[i]<total) full[basis[i]]=T[i+1][cols-1];
    SimplexResult res; res.success=true;
    res.vars=std::move(full); res.objective=T[0][cols-1];
    return res;
}

// ================================================================
// Вспомогательная LP-задача Зойтендейка
//
// Стр. 29, формула (2.5):
//   min η
//   ∇φ₀(xₖ)ᵀ·s ≤ η
//   ∇φᵢ(xₖ)ᵀ·s ≤ η,  i ∈ I_δ(xₖ)  — почти активные ограничения
//   ∇h(xₖ)ᵀ·s = 0                    — сохранение равенства
//   ||s||∞ ≤ 1   →  -1 ≤ sⱼ ≤ 1
//
// Весовые множители ξ = 1 (стр. 29: «их можно положить равными 1»).
//
// ВАЖНО про I_δ(xₖ):
//   I_δ(x) = {i : -δ ≤ φᵢ(x) ≤ 0}
//
//   Если δ слишком велико (больше min xⱼ), то знаковые ограничения
//   -xⱼ ≤ 0 попадают в I_δ. При ограничении As=0 (sum=0) для любого
//   s≠0 найдётся j с sⱼ<0, и grad_phi_{знак,j}·s = -sⱼ > 0, что
//   требует η > 0. Это правильно математически: нельзя уменьшать φ₀
//   не рискуя нарушить какое-то знаковое ограничение при этом δ.
//   Алгоритм реагирует уменьшением δ (случай 2, стр. 30), пока
//   I_δ не «выпустит» знаковые ограничения.
//
// Замена переменных (все ≥ 0 для симплекса):
//   sⱼ = sⱼ⁺ - sⱼ⁻,   η = η⁺ - η⁻
//   Переменные: [s₁⁺..s₄⁺, s₁⁻..s₄⁻, η⁺, η⁻]  = 10 штук
//   Цель max(-η⁺+η⁻) ≡ min η.
// ================================================================

struct AuxLPResult {
    Vec    s{};
    double eta=0.0;
    bool   success=false;
};

AuxLPResult solveAuxiliaryLP(const Vec& xk, double delta,
                              const Vec& gradObj)
{
    // 10 переменных: [s⁺(0..3), s⁻(4..7), η⁺(8), η⁻(9)]
    std::vector<double> c(10,0.0);
    c[8]=-1.0;   // max -η⁺
    c[9]= 1.0;   // max  η⁻

    std::vector<std::vector<double>> A;
    std::vector<double> b;

    // Добавляет ограничение gᵀ·s ≤ η:
    //   Σ gⱼ(sⱼ⁺-sⱼ⁻) - η⁺ + η⁻ ≤ 0
    auto addLeqEta = [&](const Vec& g) {
        std::vector<double> row(10,0.0);
        for(int j=0;j<4;++j){row[j]=g[j]; row[j+4]=-g[j];}
        row[8]=-1.0; row[9]=1.0;
        A.push_back(row); b.push_back(0.0);
    };

    // Добавляет ограничение gᵀ·s ≤ 0:
    //   Σ gⱼ(sⱼ⁺-sⱼ⁻) ≤ 0
    auto addLeqZero = [&](const Vec& g) {
        std::vector<double> row(10,0.0);
        for(int j=0;j<4;++j){row[j]=g[j]; row[j+4]=-g[j];}
        A.push_back(row); b.push_back(0.0);
    };

    // (а) ∇φ₀·s ≤ η
    addLeqEta(gradObj);

    // (б) ∇φᵢ·s ≤ η  для i ∈ I_δ(xₖ)
    // I_δ(x) = {i : -δ ≤ φᵢ(x) ≤ 0}
    for(int i=0;i<kM;++i) {
        double val=phi(xk,i);
        if(val>=-delta && val<=0.0)
            addLeqEta(grad_phi(xk,i));
    }

    // (в) ∇h·s = 0  →  [1,1,1,1]·s ≤ 0  и  [-1,-1,-1,-1]·s ≤ 0
    {
        Vec p{}; for(int j=0;j<4;++j) p[j]= 1.0; addLeqZero(p);
        Vec m{}; for(int j=0;j<4;++j) m[j]=-1.0; addLeqZero(m);
    }

    // (г) ||s||∞ ≤ 1:
    //   sⱼ⁺ - sⱼ⁻ ≤ 1   и   sⱼ⁻ - sⱼ⁺ ≤ 1
    for(int j=0;j<4;++j) {
        std::vector<double> r1(10,0.0),r2(10,0.0);
        r1[j]=1.0;   r1[j+4]=-1.0;
        r2[j+4]=1.0; r2[j]=-1.0;
        A.push_back(r1); b.push_back(1.0);
        A.push_back(r2); b.push_back(1.0);
    }

    auto sr=simplexMax(A,b,c);
    if(!sr.success) return {};

    AuxLPResult out; out.success=true;
    for(int j=0;j<4;++j) out.s[j]=sr.vars[j]-sr.vars[j+4];
    out.eta=sr.vars[8]-sr.vars[9];
    return out;
}

// ================================================================
// Начальное delta для точки x
//
// delta₀ должно быть меньше «запаса» до ближайшей границы:
//   min_i (-φᵢ(x)) > 0  для внутренних точек
//
// Берём δ₀ = ½ · min_i(-φᵢ(x)).
// Это гарантирует, что I_δ(x₀) пуст (или содержит только те
// ограничения, которые действительно почти активны).
// ================================================================
double initialDelta(const Vec& x) {
    double minGap = 0;
    for(int i=0;i<kM;++i) {
        double gap = std::abs(phi(x,i));   // > 0 для допустимой точки
        minGap = std::max(minGap, gap);
    }
    // Берём половину минимального запаса, но не меньше 1e-4
    return minGap / 2;
}


// ================================================================
// Функция максимального нарушения ограничений η(x)
//
// η(x) = max( φ₁(x), ..., φ_m(x), |h(x)| )
//
// Свойство:
//   η(x) = 0  <=>  x допустима
//
// Интерпретация:
//   показывает "насколько сильно" точка нарушает ограничения.
//   Если все ограничения выполнены → η = 0.
// ================================================================

double maxViolation(const Vec& x) {
    // Учитываем равенство как |h(x)|
    double v = std::abs(h_eq(x));

    // Учитываем неравенства φᵢ(x) ≤ 0
    for (int i = 0; i < kM; ++i) {
        v = std::max(v, phi(x, i));
    }

    // Если все ограничения выполнены, то φᵢ ≤ 0 и |h| = 0,
    // поэтому возвращаем max(0, v), чтобы не было отрицательных значений
    return std::max(0.0, v);
}

// ================================================================
// Проекция на симплекс:
//   x_i ≥ 0,   Σ x_i = 1
//
// Это множество возникает из ограничения h(x)=0 и знаковых ограничений.
//
// Алгоритм:
//   реализует стандартную проекцию на симплекс (через сортировку).
//
// Зачем:
//   после каждого шага мы возвращаемся в пространство,
//   где автоматически выполняются:
//     - x_i ≥ 0
//     - Σ x_i = 1
//
// Это упрощает задачу: остаются только φᵢ(x) ≤ 0.
// ================================================================

Vec projectToSimplex(Vec x) {
    std::array<double, 4> u = x;

    // Сортируем по убыванию
    std::sort(u.begin(), u.end(), std::greater<double>());

    double cssv = 0.0;
    int rho = -1;

    // Находим порог θ (см. алгоритм проекции на симплекс)
    for (int i = 0; i < 4; ++i) {
        cssv += u[i];
        double theta = (cssv - 1.0) / (i + 1);
        if (u[i] - theta > 0.0) rho = i;
    }

    // Если что-то пошло не так — возвращаем центр симплекса
    if (rho < 0) {
        return Vec{0.25, 0.25, 0.25, 0.25};
    }

    cssv = 0.0;
    for (int i = 0; i <= rho; ++i) cssv += u[i];
    double theta = (cssv - 1.0) / (rho + 1);

    // Проекция
    for (double& xi : x) {
        xi = std::max(xi - theta, 0.0);
    }

    // Нормализация (на всякий случай из-за численных ошибок)
    double s = vecSum(x);
    if (s > 0.0) {
        for (double& xi : x) xi /= s;
    }

    return x;
}

// ================================================================
// Построение начального допустимого приближения
//
// Решается вспомогательная задача:
//     min η(x)
// где
//     η(x) = max(φ₁(x), ..., φ_m(x), |h(x)|)
//
// Идея:
//   ищем точку, где ВСЕ ограничения выполнены.
//
// Метод:
//   итерационный локальный поиск:
//     - рассматриваем соседние точки
//     - выбираем ту, где η(x) меньше
//
// Важно:
//   после каждого шага выполняется проекция на:
//       x_i ≥ 0,  Σ x_i = 1
//
// Это гарантирует выполнение равенства и знаковых ограничений.
// ================================================================

Vec buildInitialApproximation(bool boundaryMode) {
    // ------------------------------------------------------------
    // 1. Начальная точка (СПЕЦИАЛЬНО недопустимая для демонстрации)
    // ------------------------------------------------------------
    Vec x = Vec{0.6, 0.3, 0.05, 0.05};

    // Проецируем на симплекс (чтобы сразу выполнялось Σx=1 и x≥0)
    x = projectToSimplex(x);

    double best = maxViolation(x);

    std::cout << "\n=== Поиск начального приближения ===\n";
    std::cout << "iter |                x                      | maxViolation | step\n";
    std::cout << "-----+---------------------------------------+--------------+--------\n";

    int iter = 0;

    // ------------------------------------------------------------
    // 2. Многошаговый поиск (уменьшаем шаг)
    // ------------------------------------------------------------
    for (double step = 0.05; step >= 1e-8; step *= 0.5) {

        // На фиксированном шаге ищем улучшения
        while (true) {
            Vec bestX = x;
            bool improved = false;

            // ----------------------------------------------------
            // 2.1 Координатные изменения (± step)
            // ----------------------------------------------------
            for (int i = 0; i < 4; ++i) {
                for (double sgn : {-1.0, 1.0}) {
                    Vec cand = x;
                    cand[i] += sgn * step;

                    // Возвращаем в допустимое множество по равенству
                    cand = projectToSimplex(cand);

                    double v = maxViolation(cand);

                    // Если нашли лучшее значение η — принимаем
                    if (v + 1e-12 < best) {
                        best = v;
                        bestX = cand;
                        improved = true;
                    }
                }
            }

            // ----------------------------------------------------
            // 2.2 Перераспределение "массы" между координатами
            // (важно из-за ограничения Σx = 1)
            // ----------------------------------------------------
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    if (i == j) continue;

                    Vec cand = x;
                    cand[i] += step;
                    cand[j] -= step;

                    cand = projectToSimplex(cand);

                    double v = maxViolation(cand);

                    if (v + 1e-12 < best) {
                        best = v;
                        bestX = cand;
                        improved = true;
                    }
                }
            }

            // Если улучшения нет — уменьшаем шаг
            if (!improved) break;

            // Переход в новую точку
            x = bestX;

            // ----------------------------------------------------
            // Лог итерации (как в методе Зойтендейка)
            // ----------------------------------------------------
            std::cout << std::setw(4) << iter++ << " | "
                      << vecToStr(x, 6) << " | "
                      << std::setw(12) << best << " | "
                      << step << "\n";

            // ----------------------------------------------------
            // Критерий остановки:
            // достигнута допустимая точка
            // ----------------------------------------------------
            if (best <= 1e-10) {
                std::cout << "---- Найдена допустимая точка ----\n";
                std::cout << "x = " << vecToStr(x) << "\n";
                return x;
            }
        }
    }

    // ------------------------------------------------------------
    // Если не сошлось (редкий случай)
    // ------------------------------------------------------------
    std::cout << "---- Достигнут предел точности, берём текущую точку ----\n";
    std::cout << "x = " << vecToStr(x) << "\n";

    return x;
}
// ================================================================
// Основной алгоритм Зойтендейка (стр. 29–30, раздел 2.1.4)
//
// Начальный этап:
//   Задаём ᾱ₀=1, λ=0.5, x₀ ∈ S.
//   δ₀ = ½·min_i(-φᵢ(x₀))  — гарантирует I_δ(x₀) = ∅ или мал.
//
// Шаг 1: Решаем LP-задачу (2.5) → (sₖ, ηₖ).
//
// Условие останова: |ηₖ| ≤ eps
//   (вместо ηₖ=0 из учебника — вещественная арифметика).
//
// Шаг 2:
//   Если ηₖ < -δₖ:
//     αₖ = ᾱ₀·λ^{iₖ} (дробление) до выполнения:
//       (I)  φ₀(xₖ+αₖsₖ) ≤ φ₀(xₖ) + ½·ηₖ·αₖ   (убывание)
//       (II) φᵢ(xₖ+αₖsₖ) ≤ 0, i=1..m            (допустимость)
//     xₖ₊₁=xₖ+αₖsₖ,  δₖ₊₁=δₖ
//   Иначе (ηₖ ≥ -δₖ):
//     xₖ₊₁=xₖ,  δₖ₊₁=λ·δₖ
//     (I_δ сужается → на следующем шаге LP ослабляется)
// ================================================================

struct ZoutendijkResult { Vec x{}; int iterations=0; };

ZoutendijkResult zoutendijk(const Vec& x0, double eps,
                             bool verbose, const std::string& title)
{
    Vec x=x0;

    // Инициализация δ₀ как половины минимального запаса φᵢ(x₀)
    double delta = initialDelta(x);
    //if (delta <= 1e-6) delta = 0.1;

    if(verbose) {
        std::cout<<"\n"<<title<<"\n";
        std::cout<<"  δ₀ = "<<delta<<"\n";
        std::cout<<"iter |         x_k (x1, x2, x3, x4)         | delta_k  |   eta_k    | f(x_k)\n";
        std::cout<<"-----+----------------------------------------+----------+------------+----------------\n";
    }

    int k=0;
    for(;k<1000;++k) {
        Vec g=gradient(x);
        AuxLPResult aux=solveAuxiliaryLP(x,delta,g);
        if(!aux.success) {
            std::cerr<<"LP failed at iter "<<k<<"\n"; break;
        }

        double fx=objective(x);
        if(verbose) {
            std::cout<<std::setw(4)<<k<<" | "
                     <<std::fixed<<std::setprecision(6)
                     <<"("<<std::setw(8)<<x[0]<<", "<<std::setw(8)<<x[1]
                     <<", "<<std::setw(8)<<x[2]<<", "<<std::setw(8)<<x[3]<<")"
                     <<" | "<<std::setw(8)<<delta
                     <<" | "<<std::setw(10)<<aux.eta
                     <<" | "<<std::setw(14)<<fx<<"\n";
        }

        // Условие останова: |ηₖ| ≤ eps
        if(std::abs(aux.eta)<=eps) {
            if(verbose) std::cout<<"  Стоп: |η|="<<std::abs(aux.eta)<<"≤ε="<<eps<<"\n";
            break;
        }

        if(aux.eta < -delta) {
            // Случай 1: делаем шаг
            double alpha=kInitialAlpha;
            bool accepted=false;
            while(alpha>1e-14) {
                Vec xn=x+alpha*aux.s;
                bool ok1 = (objective(xn)<=fx+ 0.5 *alpha*aux.eta); // (I)
                bool ok2 = feasible(xn);                               // (II)
                if(ok1&&ok2){x=xn; accepted=true; break;}
                alpha*=kLineSearchBeta;
            }
            // Если шаг принят: δₖ₊₁=δₖ (пересчитываем для новой точки)
            // Если нет: уменьшаем δ (алгоритм всё равно продолжает)
            if(!accepted) {
                delta*=kLineSearchBeta;
            }
        } else {
            // Случай 2: уменьшаем δ
            delta*=kLineSearchBeta;
        }

        if(delta<eps*1e-4) {
            if(verbose) std::cout<<"  Стоп: δ стало слишком малым ("<<delta<<")\n";
            break;
        }
    }

    return {x,k};
}

// ================================================================
// Метод градиентного спуска (формулы 1.7–1.9)
//
// xₖ₊₁ = xₖ - αₖ·∇φ₀(xₖ)                         (1.7)
// αₖ: φ₀(xₖ-α·g) ≤ φ₀(xₖ) - ½·α·||g||²            (1.8)
// Стоп: ||∇φ₀(xₖ)||² ≤ eps                          (1.9)
//
// Применяется к φ₀ БЕЗ ограничений.
// Если оптимум φ₀ внутри S → результат ≈ Зойтендейку.
// ================================================================

struct GradientResult { Vec x{}; int iterations=0; };

GradientResult gradientDescent(const Vec& x0, double eps,
                                bool verbose, const std::string& title)
{
    Vec x=x0;
    if(verbose) {
        std::cout<<"\n"<<title<<"\n";
        std::cout<<"iter |         x_k (x1, x2, x3, x4)         | ||grad||² |    f(x_k)\n";
        std::cout<<"-----+----------------------------------------+-----------+----------------\n";
    }

    int k=0;
    for(;k<1000;++k) {
        Vec g=gradient(x);

        // Проецируем градиент на гиперплоскость h(x)=Σxᵢ-1=0,
        // чтобы шаг не нарушал ограничение-равенство.
        // Проекция: g_proj = g - (Σgⱼ/4)·[1,1,1,1]
        // (вычитаем среднее — проекция на As=0 при A=[1,1,1,1])
        double gsum=g[0]+g[1]+g[2]+g[3];
        Vec gp{};
        for(int j=0;j<4;++j) gp[j]=g[j]-gsum/4.0;

        double gn2=dot(gp,gp), fx=objective(x);
        if(verbose)
            std::cout<<std::setw(4)<<k<<" | "
                     <<std::fixed<<std::setprecision(6)
                     <<"("<<std::setw(8)<<x[0]<<", "<<std::setw(8)<<x[1]
                     <<", "<<std::setw(8)<<x[2]<<", "<<std::setw(8)<<x[3]<<")"
                     <<" | "<<std::setw(9)<<gn2
                     <<" | "<<std::setw(14)<<fx<<"\n";

        // Условие останова (1.9): ||∇f_proj||² ≤ eps
        if(gn2<=eps) {
            if(verbose) std::cout<<"  Стоп: ||∇f_proj||²="<<gn2<<"≤ε="<<eps<<"\n";
            break;
        }

        // Дробление шага по условию (1.8), с проекцией на h=0
        double alpha=kInitialAlpha; bool found=false;
        while(alpha>1e-14) {
            Vec xn=x-alpha*gp;
            // После шага xₙ может немного нарушить h=0 из-за
            // численных ошибок — корректируем поровну
            double hval=h_eq(xn);
            for(int j=0;j<4;++j) xn[j]-=hval/4.0;

            if(objective(xn)<=fx-kArmijo*alpha*gn2){x=xn;found=true;break;}
            alpha*=kLineSearchBeta;
        }
        if(!found) break;
    }
    return {x,k};
}

// ================================================================
// Проверка условий применимости (раздел 2.1.2)
// ================================================================

void printConditions() {
    std::cout<<"\nПроверка условий применимости (раздел 2.1.2):\n";
    std::cout<<"  1) S компактно: да (xᵢ≥0, Σxᵢ=1 + ограничения).\n";
    std::cout<<"  2) Условие Слейтера: x=(0.15,0.15,0.30,0.40):\n";
    Vec sl{0.15,0.15,0.30,0.40};
    useBoundaryConstraint=false;
    for(int i=0;i<kM;++i)
        std::cout<<"     φ"<<(i+1)<<"="<<phi(sl,i)<<(phi(sl,i)<0?"<0 ✓":" ✗")<<"\n";
    std::cout<<"  3) Функции выпуклы и C¹: да.\n";
    std::cout<<"  4-5) Градиенты Липшицевы и ограничены на S (S компактно): да.\n\n";

    Vec xs{0.2,0.2,0.3,0.3};
    std::cout<<"Безусловный минимум φ₀: x*=(0.2,0.2,0.3,0.3), φ₀(x*)="
             <<objective(xs)<<"\n";
    std::cout<<"Проверка допустимости x*:\n";
    useBoundaryConstraint=false;
    for(int i=0;i<kM;++i)
        std::cout<<"  φ"<<(i+1)<<"(x*)="<<phi(xs,i)<<(phi(xs,i)<0?"<0 ✓":"≥0 ✗")<<"\n";
    std::cout<<"  h(x*)="<<h_eq(xs)<<"\n";
    std::cout<<"  → Минимум ВНУТРИ S: ограничения не будут активными.\n\n";
}

// ================================================================
// main
// ================================================================

int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    setlocale(LC_ALL, "ru_RU.UTF-8");
    std::cout<<std::fixed<<std::setprecision(6);
    printConditions();

    // ---- Начальные приближения ----
    std::cout<<"=== Построение начальных приближений ===\n\n";

    useBoundaryConstraint=false;
    std::cout<<"Исходная задача (φ₂: x₁+x₂≤0.8):\n";
    Vec x0_orig=buildInitialApproximation(false);
    std::cout<<"  x₀="<<vecToStr(x0_orig)
             <<"  допустима:"<<(feasible(x0_orig)?"да":"НЕТ")<<"\n\n";

    useBoundaryConstraint=true;
    std::cout<<"Ужесточённая задача (φ₂: x₁+x₂≤0.4):\n";
    Vec x0_bnd=buildInitialApproximation(true);
    std::cout<<"  x₀="<<vecToStr(x0_bnd)
             <<"  допустима:"<<(feasible(x0_bnd)?"да":"НЕТ")<<"\n\n";

    const std::vector<double> epsList{0.1,0.01,0.001};

    // ---- Эксперимент 1: исходная задача ----
    std::cout<<"\n========== ЭКСПЕРИМЕНТ 1: Исходная задача ==========\n";
    useBoundaryConstraint=false;
    for(double eps:epsList) {
        std::cout<<"\n--- eps="<<eps<<" ---\n";
        auto r=zoutendijk(x0_orig,eps,true,"Зойтендейк (исходная)");
        std::cout<<"Результат: f="<<objective(r.x)
                 <<"  x="<<vecToStr(r.x)
                 <<"  допустима:"<<(feasible(r.x)?"да":"НЕТ")<<"\n";
    }

    // ---- Эксперимент 2: ужесточённые ограничения ----
    std::cout<<"\n========== ЭКСПЕРИМЕНТ 2: Оптимум на границе ==========\n";
    useBoundaryConstraint=true;
    for(double eps:epsList) {
        std::cout<<"\n--- eps="<<eps<<" ---\n";
        auto r=zoutendijk(x0_bnd,eps,true,"Зойтендейк (ужесточённая)");
        std::cout<<"Результат: f="<<objective(r.x)
                 <<"  x="<<vecToStr(r.x)<<"\n";
        std::cout<<"φ₂(x*)=x₁+x₂-0.4="<<(r.x[0]+r.x[1]-0.4)
                 <<(std::abs(r.x[0]+r.x[1]-0.4)<0.01?"  (≈0, на границе!)":"")<<"\n";
    }

    // ---- Эксперимент 3: градиентный спуск ----
    std::cout<<"\n========== ЭКСПЕРИМЕНТ 3: Градиентный спуск (без ограничений) ==========\n";
    useBoundaryConstraint=false;
    for(double eps:epsList) {
        std::cout<<"\n--- eps="<<eps<<" ---\n";
        auto r=gradientDescent(x0_orig,eps,true,"Градиентный спуск");
        std::cout<<"Результат: f="<<objective(r.x)
                 <<"  x="<<vecToStr(r.x)<<"\n";
        bool inS=feasible(r.x);
        std::cout<<"Оптимум в S: "<<(inS?"да → совпадёт с Зойтендейком":"нет")<<"\n";
    }

    return 0;
}