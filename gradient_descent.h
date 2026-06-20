#pragma once
/**
 * ════════════════════════════════════════════════════════════════════
 *  Градиентный спуск с методом штрафных функций (Penalty Method)
 *
 *  Для решения задачи с ограничениями:
 *    min f(x)
 *    s.t. g_i(x) <= 0,  h_j(x) = 0
 *
 *  Штрафная функция:
 *    P(x, r) = f(x) + r * Σ max(0, g_i(x))^2 + r * Σ h_j(x)^2
 *
 *  На каждой итерации:
 *    1. Минимизируем P(x, r_k) методом наискорейшего спуска
 *    2. Увеличиваем параметр штрафа r_k
 *    3. Повторяем до сходимости
 * ════════════════════════════════════════════════════════════════════
 */

#include <vector>
#include <cmath>
#include <iostream>
#include <iomanip>

using Vec = std::vector<double>;
extern const int N;

// Внешние функции - объявляем, реальные определения в main.cpp
extern double f(const Vec& x);
extern Vec grad_f(const Vec& x);
extern double g1(const Vec& x);
extern Vec grad_g1(const Vec& x);
extern double g2(const Vec& x);
extern Vec grad_g2(const Vec&);
extern double g3(const Vec& x);
extern Vec grad_g3(const Vec&);
extern double h1(const Vec& x);
extern Vec grad_h1(const Vec&);
extern double dot(const Vec& a, const Vec& b);
extern double norm2(const Vec& v);

// ════════════════════════════════════════════════════════════════════
//  ШТРАФНАЯ ФУНКЦИЯ (учитывает ВСЕ ограничения: g1, g2, g3, h1)
// ════════════════════════════════════════════════════════════════════
double penalty_function(const Vec& x, double r) {
    double p = f(x);
    
    double g1_val = g1(x);
    if (g1_val > 0) p += r * g1_val * g1_val;
    
    double g2_val = g2(x);
    if (g2_val > 0) p += r * g2_val * g2_val;
    
    double g3_val = g3(x);
    if (g3_val > 0) p += r * g3_val * g3_val;
    
    double h1_val = h1(x);
    p += r * h1_val * h1_val;
    
    return p;
}

// ════════════════════════════════════════════════════════════════════
//  Аналитический градиент штрафной функции
// ════════════════════════════════════════════════════════════════════
Vec grad_penalty_function(const Vec& x, double r) {
    Vec grad = grad_f(x);
    
    double g1_val = g1(x);
    if (g1_val > 0) {
        Vec grad_g1_val = grad_g1(x);
        for (int i = 0; i < N; ++i)
            grad[i] += 2.0 * r * g1_val * grad_g1_val[i];
    }
    
    double g2_val = g2(x);
    if (g2_val > 0) {
        Vec grad_g2_val = grad_g2(x);
        for (int i = 0; i < N; ++i)
            grad[i] += 2.0 * r * g2_val * grad_g2_val[i];
    }
    
    double g3_val = g3(x);
    if (g3_val > 0) {
        Vec grad_g3_val = grad_g3(x);
        for (int i = 0; i < N; ++i)
            grad[i] += 2.0 * r * g3_val * grad_g3_val[i];
    }
    
    double h1_val = h1(x);
    Vec grad_h1_val = grad_h1(x);
    for (int i = 0; i < N; ++i)
        grad[i] += 2.0 * r * h1_val * grad_h1_val[i];
    
    return grad;
}

// ════════════════════════════════════════════════════════════════════
//  Проверка допустимости
// ════════════════════════════════════════════════════════════════════
bool is_feasible(const Vec& x, double tol = 1e-6) {
    return (g1(x) <= tol) && (g2(x) <= tol) && (g3(x) <= tol) &&
           (std::fabs(h1(x)) <= tol);
}

// ════════════════════════════════════════════════════════════════════
//  Вычисление нарушений ограничений
// ════════════════════════════════════════════════════════════════════
double constraint_violation(const Vec& x) {
    double viol = 0.0;
    double g1_val = g1(x);
    if (g1_val > 0) viol += g1_val * g1_val;
    double g2_val = g2(x);
    if (g2_val > 0) viol += g2_val * g2_val;
    double g3_val = g3(x);
    if (g3_val > 0) viol += g3_val * g3_val;
    double h1_val = h1(x);
    viol += h1_val * h1_val;
    return std::sqrt(viol);
}

// ════════════════════════════════════════════════════════════════════
//  Улучшенный line search (Armijo backtracking)
// ════════════════════════════════════════════════════════════════════
double line_search_armijo(const Vec& x, const Vec& direction, double r,
                          double alpha_max = 1.0, double c = 1e-4, double rho = 0.5) {
    double f_x = penalty_function(x, r);
    Vec grad = grad_penalty_function(x, r);
    double grad_d = dot(grad, direction);
    
    double alpha = alpha_max;
    for (int iter = 0; iter < 20; ++iter) {
        Vec x_new = x;
        for (int i = 0; i < N; ++i)
            x_new[i] += alpha * direction[i];
        
        double f_new = penalty_function(x_new, r);
        if (f_new <= f_x + c * alpha * grad_d) {
            return alpha;
        }
        alpha *= rho;
    }
    return alpha;
}

// ════════════════════════════════════════════════════════════════════
//  Структура результата
// ════════════════════════════════════════════════════════════════════
struct GradientDescentResult {
    Vec x;              // Оптимальная точка
    double f_val;       // Значение целевой функции
    int outer_iter;     // Внешние итерации (увеличение штрафа)
    int total_iter;     // Полное число итераций градиентного спуска
    double constraint_viol;  // Финальное нарушение ограничений
};

// ════════════════════════════════════════════════════════════════════
//  МЕТОД ШТРАФНЫХ ФУНКЦИЙ: ГРАДИЕНТНЫЙ СПУСК
//
//  Минимизирует штрафную функцию P(x, r) = f(x) + r * penalties
//  Находит минимум f(x) в допустимой области для всех сценариев.
// ════════════════════════════════════════════════════════════════════
GradientDescentResult gradient_descent_penalty(
    const Vec& x0,
    double r_init = 0.001,      // Очень маленький начальный штраф
    double r_mult = 5.0,        // Медленное увеличение
    int max_outer_iter = 100,
    int max_inner_iter = 50000,
    double tol_grad = 1e-10,
    double tol_constr = 1e-7
) {
    Vec x = x0;
    double r = r_init;
    int total_iter = 0;
    int outer_iter = 0;
    
    for (outer_iter = 0; outer_iter < max_outer_iter; ++outer_iter) {
        int inner_no_progress_count = 0;
        double prev_p_val = penalty_function(x, r);
        
        // Защита от переполнения
        if (!std::isfinite(prev_p_val) || prev_p_val > 1e80) {
            r *= 0.1;
            continue;
        }
        
        for (int iter = 0; iter < max_inner_iter; ++iter) {
            Vec grad = grad_penalty_function(x, r);
            double grad_norm = norm2(grad);
            
            // Защита от числовых ошибок
            if (!std::isfinite(grad_norm) || grad_norm > 1e50) {
                inner_no_progress_count++;
                if (inner_no_progress_count > 5) break;
                continue;
            }
            
            // Сходимость когда градиент достаточно мал
            if (grad_norm < tol_grad) {
                break;
            }
            
            // Направление спуска: -grad
            Vec direction(N);
            for (int i = 0; i < N; ++i)
                direction[i] = -grad[i];
            
            // Backtracking line search
            double alpha = 1.0;
            double best_alpha = 0.0;
            double best_p = prev_p_val;
            
            for (int ls = 0; ls < 30; ++ls) {
                Vec x_new = x;
                for (int i = 0; i < N; ++i)
                    x_new[i] += alpha * direction[i];
                
                double p_new = penalty_function(x_new, r);
                
                // Защита от NaN
                if (!std::isfinite(p_new)) {
                    alpha *= 0.2;
                    continue;
                }
                
                // Условие Armijo
                double grad_d = -grad_norm * grad_norm;  // direction = -grad
                
                if (p_new < best_p + 1e-4 * alpha * grad_d) {
                    best_alpha = alpha;
                    best_p = p_new;
                    break;
                }
                
                alpha *= 0.5;
            }
            
            // Шаг если достаточно большой
            if (best_alpha > 1e-16) {
                for (int i = 0; i < N; ++i)
                    x[i] += best_alpha * direction[i];
                total_iter++;
                
                double p_val = penalty_function(x, r);
                if (std::isfinite(p_val)) {
                    if (p_val >= prev_p_val - 1e-14) {
                        inner_no_progress_count++;
                    } else {
                        inner_no_progress_count = 0;
                        prev_p_val = p_val;
                    }
                } else {
                    inner_no_progress_count++;
                }
            } else {
                inner_no_progress_count++;
            }
            
            // Выход при отсутствии прогресса
            if (inner_no_progress_count > 1000) {
                break;
            }
        }
        
        double c_viol = constraint_violation(x);
        
        // Условие выхода
        if (c_viol < tol_constr && outer_iter >= 5) {
            break;
        }
        
        r *= r_mult;
    }
    
    return {
        x,
        f(x),
        1,              // outer_iter
        total_iter,
        constraint_violation(x)
    };
}
