import os
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import joblib
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

BASE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(BASE, "notebooks", "project_data.pkl")
BG, CARD = "#0B1120", "#172235"
TEXT, MUTED = "#F3F6FC", "#9AA9BD"
BLUE, GREEN, ORANGE = "#4F8CFF", "#22C55E", "#F59E0B"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def load_data():
    if not os.path.exists(FILE):
        raise FileNotFoundError(f"File not found: {FILE}")
    d = joblib.load(FILE)
    if not {"df", "df_clean", "preprocessor", "models", "results"}.issubset(d):
        raise ValueError("Required project data is missing.")
    return d


class App(ctk.CTk):
    def __init__(self, d):
        super().__init__()
        self.df, self.clean = d["df"], d["df_clean"]
        self.models, self.results = d["models"], d["results"]
        self.title("Adult Income Prediction | Machine Learning")
        self.geometry("1280x800")
        self.minsize(1050, 680)
        self.configure(fg_color=BG)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        side = ctk.CTkFrame(self, width=220, fg_color="#111827",
                            corner_radius=0)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        self.label(side, "◈ INCOME AI", BLUE, 23, "bold").pack(pady=25)
        self.nav = {}
        self.pages = ["Dashboard", "Data Visualization",
                      "Preprocessing", "Models & Evaluation"]
        for p in self.pages:
            b = ctk.CTkButton(side, text=p, anchor="w",
                command=lambda x=p: self.show(x))
            b.pack(fill="x", padx=12, pady=5)
            self.nav[p] = b
        self.label(side, "● Models trained", GREEN).pack(side="bottom", pady=20)

        main = ctk.CTkFrame(self, fg_color=BG)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)
        self.title_label = self.label(main, "", TEXT, 25, "bold")
        self.title_label.grid(row=0, column=0, sticky="w", padx=25, pady=20)
        self.body = ctk.CTkScrollableFrame(main, fg_color=BG)
        self.body.grid(row=1, column=0, sticky="nsew", padx=15, pady=5)
        self.show("Dashboard")

    def label(self, parent, text, color=TEXT, size=12, weight="normal"):
        return ctk.CTkLabel(parent, text=text, text_color=color,
                            font=ctk.CTkFont(size=size, weight=weight),
                            wraplength=850)

    def card(self, parent=None):
        return ctk.CTkFrame(parent or self.body, fg_color=CARD,
                            corner_radius=12)

    def heading(self, title, subtitle):
        self.label(self.body, title, TEXT, 20, "bold").pack(
            anchor="w", padx=8, pady=(8, 2))
        self.label(self.body, subtitle, MUTED).pack(
            anchor="w", padx=8, pady=(0, 12))

    def metric(self, parent, title, value, note):
        c = self.card(parent)
        for t, color, size in [
            (title, MUTED, 11), (value, TEXT, 23), (note, MUTED, 10)]:
            self.label(c, str(t), color, size,
                       "bold" if size == 23 else "normal").pack(
                anchor="w", padx=12, pady=4)
        return c

    def fig(self, size=(8, 3)):
        return Figure(figsize=size, dpi=100, facecolor=CARD)

    def style(self, ax):
        ax.set_facecolor(CARD)
        ax.tick_params(colors=MUTED)
        ax.title.set_color(TEXT)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        for s in ax.spines.values():
            s.set_color("#34445D")
        ax.grid(axis="y", alpha=.15)

    def chart(self, f, parent=None):
        c = self.card(parent)
        c.pack(fill="x", padx=5, pady=7)
        canvas = FigureCanvasTkAgg(f, master=c)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

    def show(self, page):
        self.title_label.configure(text=page)
        for p, b in self.nav.items():
            b.configure(fg_color="#1D2B42" if p == page else "#333333")
        for w in self.body.winfo_children():
            w.destroy()
        getattr(self, {"Dashboard": "dashboard",
            "Data Visualization": "visualization",
            "Preprocessing": "preprocessing",
            "Models & Evaluation": "evaluation"}[page])()

    def dashboard(self):
        self.heading("Project overview", "Predict annual income above $50K.")
        row = ctk.CTkFrame(self.body, fg_color="transparent")
        row.pack(fill="x")
        for i in range(4):
            row.grid_columnconfigure(i, weight=1)
        items = [
            ("Original records", f"{len(self.df):,}", "Raw rows"),
            ("Clean records", f"{len(self.clean):,}", "Cleaned rows"),
            ("Features", self.df.shape[1]-1, "Input columns"),
            ("Models trained", len(self.models), "Classifiers")]
        for i, item in enumerate(items):
            self.metric(row, *item).grid(row=0, column=i, padx=4, sticky="ew")
        self.label(self.card(), "", TEXT).pack()
        self.label(self.body, "Adult Census Income predicts whether "
            "annual income exceeds $50K using machine learning.", TEXT).pack(
            anchor="w", padx=8, pady=12)
        if "income" in self.clean:
            f = self.fig()
            ax = f.add_subplot(111)
            v = self.clean["income"].value_counts()
            ax.bar(v.index.astype(str), v.values, color=[BLUE, GREEN])
            ax.set_title("Income distribution after cleaning")
            ax.set_xlabel("0: <=50K, 1: >50K")
            ax.set_ylabel("Records")
            self.style(ax)
            f.tight_layout()
            self.chart(f)

    def visualization(self):
        self.heading("Data visualization", "Before and after cleaning.")
        f = self.fig((9, 3.2))
        a, b = f.subplots(1, 2)
        for ax, df, title, color in [
            (a, self.df, "Income before cleaning", BLUE),
            (b, self.clean, "Income after cleaning", GREEN)]:
            if "income" in df:
                v = df["income"].astype(str).value_counts()
                ax.bar(v.index, v.values, color=color)
                ax.set_title(title)
                ax.set_ylabel("Count")
                self.style(ax)
        f.tight_layout()
        self.chart(f)

        f = self.fig()
        ax = f.add_subplot(111)
        ax.bar(["Before cleaning", "After cleaning"], [
            int(self.df.isin(["?"]).sum().sum()),
            int(self.clean.isnull().sum().sum())], color=[ORANGE, GREEN])
        ax.set_title("Missing values before and after cleaning")
        self.style(ax)
        f.tight_layout()
        self.chart(f)

        if "age" in self.df:
            f = self.fig()
            ax = f.add_subplot(111)
            age = pd.to_numeric(self.df["age"], errors="coerce").dropna()
            ax.hist(age, bins=25, color=BLUE)
            ax.set_title("Age distribution - original dataset")
            ax.set_xlabel("Age")
            ax.set_ylabel("Frequency")
            self.style(ax)
            f.tight_layout()
            self.chart(f)

    def preprocessing(self):
        self.heading("Preprocessing", "Data preparation workflow.")
        steps = [
            "Create a clean copy of the dataset",
            "Replace '?' missing markers with NaN",
            "Remove duplicate records",
            "Fill missing categories with Unknown",
            "Encode income: 0 (<=50K), 1 (>50K)",
            "Separate input features and target",
            "Use stratified train-test split",
            "OneHotEncoder and StandardScaler"]
        for i, text in enumerate(steps, 1):
            self.label(self.card(), f"{i:02}. {text}", TEXT).pack(
                fill="x", padx=12, pady=10)
            self.body.winfo_children()[-1].pack(
                fill="x", padx=5, pady=4)
        self.label(self.body,
            f"Rows: {len(self.clean):,}\n"
            f"Columns: {self.clean.shape[1]}\n"
            f"Missing values: {self.clean.isnull().sum().sum()}\n"
            f"Duplicates: {self.clean.duplicated().sum()}",
            GREEN).pack(anchor="w", padx=10, pady=15)

    def evaluation(self):
        self.heading("Models & evaluation", "Select a trained model.")
        names = list(self.models)
        if not names:
            self.label(self.body, "No saved models.", ORANGE).pack()
            return
        self.choice = ctk.StringVar(value=names[0])
        ctk.CTkOptionMenu(self.body, values=names, variable=self.choice,
                          command=lambda _: self.render()).pack(pady=10)
        self.area = ctk.CTkFrame(self.body, fg_color="transparent")
        self.area.pack(fill="both", expand=True)
        self.render()

    def render(self):
        for w in self.area.winfo_children():
            w.destroy()
        name = self.choice.get()
        r = self.results.get(name)
        if r is None:
            self.label(self.area, "No evaluation result.", ORANGE).pack()
            return
        report = r["report"].get("1", {})
        row = ctk.CTkFrame(self.area, fg_color="transparent")
        row.pack(fill="x")
        for i in range(4):
            row.grid_columnconfigure(i, weight=1)
        items = [
            ("Accuracy", f'{r["accuracy"]:.2%}', "Overall accuracy"),
            ("Precision", f'{report.get("precision", 0):.2%}', "Class 1"),
            ("Recall", f'{report.get("recall", 0):.2%}', "Class 1"),
            ("F1-score", f'{report.get("f1-score", 0):.2%}', "Class 1")]
        for i, item in enumerate(items):
            self.metric(row, *item).grid(row=0, column=i, padx=4, sticky="ew")

        f = self.fig()
        ax = f.add_subplot(111)
        cm = r["confusion_matrix"]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name} - Confusion Matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_xticks([0, 1], ["<=50K (0)", ">50K (1)"])
        ax.set_yticks([0, 1], ["<=50K (0)", ">50K (1)"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="#102033")
        f.colorbar(im, ax=ax)
        f.tight_layout()
        self.chart(f, self.area)

        f = self.fig()
        ax = f.add_subplot(111)
        names = list(self.results)
        scores = [self.results[n]["accuracy"]*100 for n in names]
        bars = ax.bar(names, scores, color=[BLUE, GREEN, ORANGE])
        ax.set_ylim(0, 100)
        ax.set_title("Accuracy across trained models")
        ax.set_ylabel("Accuracy (%)")
        self.style(ax)
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x()+bar.get_width()/2, score+1,
                    f"{score:.2f}%", ha="center", color=TEXT)
        f.tight_layout()
        self.chart(f, self.area)


if __name__ == "__main__":
    try:
        App(load_data()).mainloop()
    except Exception as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Startup error", str(e))
        root.destroy()