import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np

from data_loader import load_biosignal
from analytics import perform_tests, forecast_series, calculate_accuracy, get_decomposition

class ModernMedicalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Система аналізу та прогнозування медичних біосигналів")
        self.root.geometry("1180x840")
        self.root.configure(bg="#f4f6f9")
        
        self.signal = None
        self.channel_name = ""
        self.saved_hurst = 0.5
        
        self.var_ar = tk.BooleanVar(value=False)
        self.var_ma = tk.BooleanVar(value=False)
        self.var_arima = tk.BooleanVar(value=False)
        self.var_arfima = tk.BooleanVar(value=False)
        
        self.setup_styles()
        
        self.sidebar = tk.Frame(root, width=290, bg="#1e293b", padx=15, pady=20)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)
        
        self.main_content = tk.Frame(root, bg="#f4f6f9", padx=20, pady=15)
        self.main_content.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        tk.Label(self.sidebar, text="КЕРУВАННЯ СИСТЕМОЮ", font=("Arial", 11, "bold"), fg="#f8fafc", bg="#1e293b").pack(pady=(0,20))
        
        self.btn_load = tk.Button(self.sidebar, text="Відкрити біосигнал", command=self.load_data, font=("Arial", 10, "bold"), bg="#38bdf8", fg="#0f172a", relief=tk.FLAT, height=2, width=24)
        self.btn_load.pack(pady=20)
        
        tk.Label(self.sidebar, text="Відображати на графіку:", font=("Arial", 10), fg="#94a3b8", bg="#1e293b").pack(pady=(15,5), anchor="w")
        tk.Checkbutton(self.sidebar, text="Модель AR", variable=self.var_ar, font=("Arial", 10), bg="#1e293b", fg="#f8fafc", selectcolor="#334155", activebackground="#1e293b", activeforeground="#f8fafc").pack(anchor="w", pady=4)
        tk.Checkbutton(self.sidebar, text="Модель MA", variable=self.var_ma, font=("Arial", 10), bg="#1e293b", fg="#f8fafc", selectcolor="#334155", activebackground="#1e293b", activeforeground="#f8fafc").pack(anchor="w", pady=4)
        tk.Checkbutton(self.sidebar, text="Модель ARIMA", variable=self.var_arima, font=("Arial", 10), bg="#1e293b", fg="#f8fafc", selectcolor="#334155", activebackground="#1e293b", activeforeground="#f8fafc").pack(anchor="w", pady=4)
        tk.Checkbutton(self.sidebar, text="Модель ARFIMA", variable=self.var_arfima, font=("Arial", 10), bg="#1e293b", fg="#f8fafc", selectcolor="#334155", activebackground="#1e293b", activeforeground="#f8fafc").pack(anchor="w", pady=4)
        
        tk.Label(self.sidebar, text="Горизонт прогнозу (точок):", font=("Arial", 10), fg="#94a3b8", bg="#1e293b").pack(pady=(15,5), anchor="w")
        
        self.frame_steps = tk.Frame(self.sidebar, bg="#1e293b")
        self.frame_steps.pack(fill=tk.X, pady=5)
        
        self.btn_steps_left = tk.Button(self.frame_steps, text="◀", command=self.steps_backward, font=("Arial", 10, "bold"), bg="#334155", fg="#f8fafc", relief=tk.FLAT, width=4, height=1)
        self.btn_steps_left.pack(side=tk.LEFT)
        
        self.entry_steps = tk.Entry(self.frame_steps, font=("Arial", 11, "bold"), justify="center", width=8)
        self.entry_steps.insert(0, "10") 
        self.entry_steps.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6, ipady=3)
        
        self.btn_steps_right = tk.Button(self.frame_steps, text="▶", command=self.steps_forward, font=("Arial", 10, "bold"), bg="#334155", fg="#f8fafc", relief=tk.FLAT, width=4, height=1)
        self.btn_steps_right.pack(side=tk.RIGHT)
        
        tk.Label(self.sidebar, text="Точка старту прогнозу:", font=("Arial", 10), fg="#94a3b8", bg="#1e293b").pack(pady=(15,5), anchor="w")
        
        self.frame_spin = tk.Frame(self.sidebar, bg="#1e293b")
        self.frame_spin.pack(fill=tk.X, pady=5)
        
        self.btn_start_left = tk.Button(self.frame_spin, text="◀", command=self.step_backward, font=("Arial", 10, "bold"), bg="#334155", fg="#f8fafc", relief=tk.FLAT, width=4, height=1)
        self.btn_start_left.pack(side=tk.LEFT)
        
        self.entry_start = tk.Entry(self.frame_spin, font=("Arial", 11, "bold"), justify="center", width=8)
        self.entry_start.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6, ipady=3)
        
        self.btn_start_right = tk.Button(self.frame_spin, text="▶", command=self.step_forward, font=("Arial", 10, "bold"), bg="#334155", fg="#f8fafc", relief=tk.FLAT, width=4, height=1)
        self.btn_start_right.pack(side=tk.RIGHT)

        self.lbl_range_hint = tk.Label(self.sidebar, text="Доступно: після завантаження", font=("Arial", 9, "italic"), fg="#64748b", bg="#1e293b")
        self.lbl_range_hint.pack(anchor="w", padx=5, pady=(2, 0))
        
        self.btn_analyze = tk.Button(self.sidebar, text="Запустити аналітику", command=self.analyze, state=tk.DISABLED, font=("Arial", 10, "bold"), bg="#10b981", fg="#ffffff", relief=tk.FLAT, height=2)
        self.btn_analyze.pack(fill=tk.X, pady=(30, 0))
    

        self.frame_diag = tk.LabelFrame(self.main_content, text=" ЕКСПРЕС-ДІАГНОСТИКА СИГНАЛУ", font=("Arial", 10, "bold"), bg="#ffffff", fg="#1e293b", padx=15, pady=12)
        self.frame_diag.pack(fill=tk.BOTH, expand=False, pady=(0, 15))
        
        self.txt_diag = tk.Text(self.frame_diag, font=("Consolas", 11), bg="#ffffff", fg="#1e293b", height=9, bd=0, highlightthickness=0)
        self.txt_diag.pack(fill=tk.X, anchor="w")
        
        self.txt_diag.tag_configure("success", foreground="#16a34a", font=("Consolas", 11, "bold"))
        self.txt_diag.tag_configure("warning", foreground="#d97706", font=("Consolas", 11, "bold"))
        self.txt_diag.tag_configure("danger", foreground="#dc2626", font=("Consolas", 11, "bold"))
        
        self.txt_diag.insert(tk.END, "Очікування завантаження фізіологічного сигналу для проведення тестів...")
        self.txt_diag.config(state=tk.DISABLED)
        
        self.lbl_leaderboard = tk.Label(self.frame_diag, text="", font=("Arial", 10, "bold"), bg="#ffffff", fg="#0f172a", justify="left")
        self.lbl_leaderboard.pack(anchor="w", pady=(10, 0))

        self.frame_graph = tk.Frame(self.main_content, bg="#ffffff", bd=1, relief=tk.SOLID)
        self.frame_graph.pack(fill=tk.BOTH, expand=True)
        
        self.fig, self.ax = plt.subplots(figsize=(9, 4.2), facecolor="#ffffff")
        self.ax.set_facecolor("#f8fafc")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame_graph)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.frame_graph)
        self.toolbar.update()
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

    def load_data(self):
        filepath = filedialog.askopenfilename(filetypes=[("Медичні файли", "*.edf *.csv *.txt")])
        if not filepath:
            return
            
        try:
            self.lbl_leaderboard.config(text="") 
            self.signal, self.channel_name = load_biosignal(filepath)
            self.btn_analyze.config(state=tk.NORMAL)
            
            default_start = int(len(self.signal) * 0.8)
            self.entry_start.delete(0, tk.END)
            self.entry_start.insert(0, str(default_start))

            self.lbl_range_hint.config(text=f"Доступний діапазон: 0 - {len(self.signal) - 1}", fg="#94a3b8")
            
            self.ax.clear()
            self.ax.plot(self.signal, label=f"Вхідний біосигнал ({self.channel_name})", color="#0ea5e9", linewidth=1.2)
            self.ax.set_title("Завантажений фізіологічний часовий ряд", fontsize=11, fontweight="bold", color="#1e293b")
            self.ax.grid(True, linestyle='--', color="#cbd5e1", alpha=0.7)
            self.ax.legend(loc="upper right")
            
            self.toolbar.update()
            self.canvas.draw()

            res = perform_tests(self.signal)
            self.saved_hurst = res['hurst']
            
            self.txt_diag.config(state=tk.NORMAL)
            self.txt_diag.delete("1.0", tk.END)
            
            self.txt_diag.insert(tk.END, f"[1] Перевірка стаціонарності (Тест Дікі-Фуллера): p-value = {res['adf_p']:.4g}\n")
            if res['is_stationary']:
                self.txt_diag.insert(tk.END, "    -> Висновок: Ряд СТАЦІОНАРНИЙ\n\n", "success")
            else:
                self.txt_diag.insert(tk.END, "    -> Висновок: Ряд НЕСТАЦІОНАРНИЙ (потрібне взяття різниць)\n\n", "warning")
            
            self.txt_diag.insert(tk.END, f"[2] Перевірка на білий шум (Тест Льюнга-Бокса): p-value = {res['lb_p']:.4g}\n")
            if not res['is_white_noise']:
                self.txt_diag.insert(tk.END, "    -> Висновок: Дані містять закономірну структуру (придатні для прогнозу)\n\n", "success")
            else:
                self.txt_diag.insert(tk.END, "    -> Висновок: Дані є випадковим шумом\n\n", "danger")
            
            self.txt_diag.insert(tk.END, f"[3] Фрактальний аналіз (Показник Херста): H = {res['hurst']:.4g}\n")
            if res['hurst'] > 0.5:
                self.txt_diag.insert(tk.END, "    -> Висновок: Ряд ПЕРСИСТЕНТНИЙ (процес має довгу пам'ять тренду, збереження напрямку змін)", "success")
            elif abs(res['hurst'] - 0.5) < 0.05:
                self.txt_diag.insert(tk.END, "    -> Висновок: Ряд СТОХАСТИЧНИЙ (процес близький до випадкового блукання, пам'ять відсутня)", "danger")
            else:
                self.txt_diag.insert(tk.END, "    -> Висновок: Ряд АНТИПЕРСИСТЕНТНИЙ (процес має властивість повернення до середнього, хаотична мікрорегуляція)", "warning")
            
            self.txt_diag.config(state=tk.DISABLED)

            self.show_decomposition()
            
        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося зчитати структуру:\n{e}")

    def show_decomposition(self):
        if self.signal is None: return
        
        try:
            decomp = get_decomposition(self.signal)
        except Exception as e:
            messagebox.showwarning("Увага", f"Неможливо виконати декомпозицію:\n{e}")
            return
            
        top = tk.Toplevel(self.root)
        top.title("Декомпозиція часового ряду")
        top.geometry("900x700")
        top.configure(bg="#ffffff")
        
        fig_d, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 7), sharex=True, facecolor="#ffffff")
        
        ax1.plot(decomp.trend, color='#f59e0b')
        ax1.set_title("Тренд (Глобальний напрямок)", fontsize=10, fontweight="bold")
        ax1.grid(True, linestyle='--', alpha=0.5)
        
        ax2.plot(decomp.seasonal, color='#10b981')
        ax2.set_title("Сезонність (Циклічні патерни)", fontsize=10, fontweight="bold")
        ax2.grid(True, linestyle='--', alpha=0.5)
        
        ax3.plot(decomp.resid, color='#ef4444')
        ax3.set_title("Залишок (Шум / Мікрорегуляція)", fontsize=10, fontweight="bold")
        ax3.grid(True, linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        canvas_d = FigureCanvasTkAgg(fig_d, master=top)
        canvas_d.draw()
        canvas_d.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        toolbar_d = NavigationToolbar2Tk(canvas_d, top)
        toolbar_d.update()
        toolbar_d.pack(side=tk.BOTTOM, fill=tk.X)
        
        def on_closing():
            plt.close(fig_d)
            top.destroy()
            
        top.protocol("WM_DELETE_WINDOW", on_closing)

    def steps_backward(self):
        try:
            val = int(self.entry_steps.get())
            if val > 1:
                self.entry_steps.delete(0, tk.END)
                self.entry_steps.insert(0, str(val - 1))
        except ValueError:
            pass

    def steps_forward(self):
        try:
            val = int(self.entry_steps.get())
            if val < 100:  
                self.entry_steps.delete(0, tk.END)
                self.entry_steps.insert(0, str(val + 1))
        except ValueError:
            pass

    def step_backward(self):
        try:
            val = int(self.entry_start.get())
            if val > 5:  
                self.entry_start.delete(0, tk.END)
                self.entry_start.insert(0, str(val - 1))
        except ValueError:
            pass

    def step_forward(self):
        if self.signal is None: return
        try:
            val = int(self.entry_start.get())
            if val < len(self.signal) - 1:
                self.entry_start.delete(0, tk.END)
                self.entry_start.insert(0, str(val + 1))
        except ValueError:
            pass

    def analyze(self):
        if self.signal is None:
            return
            
        try:
            steps = int(self.entry_steps.get())
            if steps <= 0 or steps > 100: raise ValueError()
        except ValueError:
            messagebox.showwarning("Увага", "Вкажіть горизонт прогнозу від 1 до 100 точок")
            return
            
        try:
            start_point = int(self.entry_start.get())
            if start_point <= 5 or start_point >= len(self.signal): raise ValueError()
        except ValueError:
            messagebox.showwarning("Увага", f"Вкажіть коректну точку старту (від 6 до {len(self.signal)-1})")
            return
            
        selected_methods = []
        if self.var_ar.get(): selected_methods.append("AR")
        if self.var_ma.get(): selected_methods.append("MA")
        if self.var_arima.get(): selected_methods.append("ARIMA")
        if self.var_arfima.get(): selected_methods.append("ARFIMA")
        
        if not selected_methods:
            messagebox.showwarning("Увага", "Оберіть хоча б одну модель для відображення!")
            return
        
        self.btn_analyze.config(text="Йде аналіз... Зачекайте", state=tk.DISABLED)
        self.root.update_idletasks()
        
        try:
            train_data = self.signal[:start_point + 1]
            available_test_points = len(self.signal) - (start_point + 1)
            
            if available_test_points > 0:
                actual_test_len = min(steps, available_test_points)
                test_data = self.signal[start_point + 1 : start_point + 1 + actual_test_len]
                has_validation_data = True
            else:
                test_data = None
                has_validation_data = False
                
            self.ax.clear()
            self.ax.plot(range(len(self.signal)), self.signal, label="Реальний сигнал", color="#94a3b8", linewidth=1.2, alpha=0.5)
            
            colors = {"AR": "#d946ef", "MA": "#f59e0b", "ARIMA": "#10b981", "ARFIMA": "#ef4444"}
            
            accuracies = []
            forecast_x = range(start_point + 1, start_point + 1 + steps)
            
            last_hist_x = start_point
            last_hist_y = self.signal[start_point]
            
            for method in selected_methods:
                forecast = forecast_series(train_data, method, self.saved_hurst, steps=steps)
                
                connected_x = np.insert(np.array(forecast_x), 0, last_hist_x)
                connected_forecast = np.insert(np.array(forecast), 0, last_hist_y)
                
                self.ax.plot(connected_x, connected_forecast, label=f"Прогноз {method}", color=colors[method], linewidth=2.0)
                
                if has_validation_data:
                    trimmed_forecast = forecast[:len(test_data)]
                    acc = calculate_accuracy(test_data, trimmed_forecast)
                    accuracies.append((method, acc))
                    
            self.ax.axvline(x=start_point, color="#475569", linestyle="--", linewidth=1.5, label="Старт прогнозу")
                    
            if has_validation_data and accuracies:
                accuracies.sort(key=lambda x: x[1]) 
                leaderboard_text= f"РЕЙТИНГ ПОМИЛКИ nRMSE (Відхилення у %):\n"
                for i, (method, error) in enumerate(accuracies):
                    if i == 0:
                        leaderboard_text+= f"   * {method}: {error:.2f}% (Найкращий вибір)\n"
                    else:
                        leaderboard_text+= f"   * {method}: {error:.2f}%\n"
                self.lbl_leaderboard.config(text=leaderboard_text, fg="#0f172a")
            else:
                self.lbl_leaderboard.config(text="Прогноз спрямовано в майбутнє. Історичні дані для оцінки точності відсутні.", fg="#2563eb")
                
            self.ax.set_title("Комплексне динамічне прогнозування біосигналів", fontsize=11, fontweight="bold", color="#1e293b")
            self.ax.grid(True, linestyle='--', color="#cbd5e1", alpha=0.7)
            self.ax.legend(loc="upper right")
            
            self.toolbar.update()
            self.canvas.draw()
            
        finally:
            self.btn_analyze.config(text="Запустити аналітику", state=tk.NORMAL)

if __name__ == "__main__":
    root = tk.Tk()
    app = ModernMedicalApp(root)
    root.mainloop()