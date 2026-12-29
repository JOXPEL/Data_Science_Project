"""
Adult Census Income Dashboard
Run: python main.py
Keep project_data.pkl in the notebooks folder.
Install: pip install customtkinter pandas matplotlib scikit-learn joblib
"""
import os
import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk
import joblib
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "notebooks", "project_data.pkl")
BG, SIDEBAR, CARD = "#0B1120", "#111827", "#172235"
CARD_ALT, TEXT, MUTED = "#1D2B42", "#F3F6FC", "#9AA9BD"
ACCENT, GREEN, ORANGE = "#4F8CFF", "#22C55E", "#F59E0B"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"'{DATA_FILE}' was not found.\n"
            "Run the notebook cell that saves project_data.pkl (inside the notebooks folder)."
        )
    data = joblib.load(DATA_FILE)
    required = {"df", "df_clean", "preprocessor", "models", "results"}
    missing = required - set(data)
    if missing:
        raise ValueError("Missing saved project items: " + ", ".join(sorted(missing)))
    return data


class App(ctk.CTk):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.df = data["df"]
        self.clean = data["df_clean"]
        self.models = data["models"]
        self.results = data["results"]

        self.title("Adult Income Prediction | Machine Learning")
        self.geometry("1280x800")
        self.minsize(1050, 680)
        self.configure(fg_color=BG)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = ctk.CTkFrame(self, width=235, corner_radius=0, fg_color=SIDEBAR)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        ctk.CTkLabel(self.sidebar, text="◈", text_color=ACCENT,
                     font=ctk.CTkFont(size=34, weight="bold")).pack(anchor="w", padx=22, pady=(28, 0))
        ctk.CTkLabel(self.sidebar, text="INCOME AI", text_color=TEXT,
                     font=ctk.CTkFont(size=21, weight="bold")).pack(anchor="w", padx=22)
        ctk.CTkLabel(self.sidebar, text="Machine Learning Project", text_color=MUTED,
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=22, pady=(2, 28))
        ctk.CTkLabel(self.sidebar, text="WORKSPACE", text_color="#71829A",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=22, pady=(0, 8))

        self.nav = {}
        for title, icon in [
            ("Dashboard", "⌂"), ("Data Visualization", "▥"),
            ("Preprocessing", "⚙"), ("Models & Evaluation", "◉")
        ]:
            b = ctk.CTkButton(
                self.sidebar, text=f"   {icon}    {title}", anchor="w", height=44,
                corner_radius=10, fg_color="transparent", hover_color=CARD_ALT,
                text_color=MUTED, font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda p=title: self.show_page(p)
            )
            b.pack(fill="x", padx=13, pady=4)
            self.nav[title] = b

        status = ctk.CTkFrame(self.sidebar, fg_color=CARD, corner_radius=12)
        status.pack(side="bottom", fill="x", padx=15, pady=18)
        ctk.CTkLabel(status, text="PROJECT STATUS", text_color=MUTED,
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=13, pady=(12, 3))
        ctk.CTkLabel(status, text="●  Models trained", text_color=GREEN,
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=13, pady=(0, 12))

        main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_rowconfigure(1, weight=1)
        main.grid_columnconfigure(0, weight=1)
        header = ctk.CTkFrame(main, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=30, pady=(23, 12))
        header.grid_columnconfigure(0, weight=1)
        self.title_label = ctk.CTkLabel(header, text="", text_color=TEXT,
                                        font=ctk.CTkFont(size=26, weight="bold"))
        self.title_label.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(header, text="ADULT CENSUS INCOME DATASET", text_color=MUTED,
                     font=ctk.CTkFont(size=10, weight="bold")).grid(row=0, column=1, sticky="e")
        self.body = ctk.CTkScrollableFrame(main, fg_color=BG, corner_radius=0)
        self.body.grid(row=1, column=0, sticky="nsew", padx=22, pady=(0, 18))
        self.show_page("Dashboard")

    def clear(self):
        for w in self.body.winfo_children():
            w.destroy()

    def heading(self, title, subtitle):
        ctk.CTkLabel(self.body, text=title, text_color=TEXT,
                     font=ctk.CTkFont(size=21, weight="bold")).pack(anchor="w", padx=8, pady=(8, 2))
        ctk.CTkLabel(self.body, text=subtitle, text_color=MUTED,
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=8, pady=(0, 15))

    def card(self, parent=None):
        return ctk.CTkFrame(parent or self.body, fg_color=CARD, corner_radius=15)

    def metric(self, parent, title, value, note):
        c = self.card(parent)
        ctk.CTkLabel(c, text=title.upper(), text_color=MUTED,
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=15, pady=(14, 4))
        ctk.CTkLabel(c, text=str(value), text_color=TEXT,
                     font=ctk.CTkFont(size=25, weight="bold")).pack(anchor="w", padx=15)
        ctk.CTkLabel(c, text=note, text_color=MUTED,
                     font=ctk.CTkFont(size=10)).pack(anchor="w", padx=15, pady=(3, 14))
        return c

    def figure(self, fig, parent=None):
        box = self.card(parent)
        box.pack(fill="x", padx=5, pady=8)
        canvas = FigureCanvasTkAgg(fig, master=box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=9, pady=9)

    def make_fig(self, size=(8, 3.2)):
        return Figure(figsize=size, dpi=100, facecolor=CARD)

    def style_ax(self, ax):
        ax.set_facecolor(CARD)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for s in ax.spines.values():
            s.set_color("#34445D")
        ax.grid(axis="y", alpha=0.15, color=MUTED)

    def show_page(self, page):
        self.title_label.configure(text=page)
        for name, button in self.nav.items():
            button.configure(fg_color=CARD_ALT if name == page else "transparent",
                             text_color=TEXT if name == page else MUTED)
        self.clear()
        {
            "Dashboard": self.dashboard,
            "Data Visualization": self.visualization,
            "Preprocessing": self.preprocessing,
            "Models & Evaluation": self.evaluation
        }[page]()

    def dashboard(self):
        self.heading("Project overview", "Predicting whether annual income exceeds $50K.")
        original_rows = len(self.df)
        clean_rows = len(self.clean)
        metrics = ctk.CTkFrame(self.body, fg_color="transparent")
        metrics.pack(fill="x", padx=3)
        for i in range(4):
            metrics.grid_columnconfigure(i, weight=1)
        cards = [
            ("Original records", f"{original_rows:,}", "Raw dataset rows"),
            ("Clean records", f"{clean_rows:,}", "After removing duplicates"),
            ("Features", self.df.shape[1] - 1, "Input columns"),
            ("Models trained", len(self.models), "Classification models")
        ]
        for i, item in enumerate(cards):
            self.metric(metrics, *item).grid(row=0, column=i, sticky="ew", padx=5)

        about = self.card()
        about.pack(fill="x", padx=5, pady=14)
        ctk.CTkLabel(about, text="ABOUT THE PROJECT", text_color=ACCENT,
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=17, pady=(15, 5))
        ctk.CTkLabel(
            about,
            text=("This project uses the Adult Census Income dataset to classify whether a person "
                  "earns more than $50K per year. The workflow includes data visualization, "
                  "cleaning, preprocessing, model training, and evaluation."),
            text_color=TEXT, wraplength=850, justify="left",
            font=ctk.CTkFont(size=13)
        ).pack(anchor="w", padx=17, pady=(0, 16))

        if "income" in self.clean.columns:
            counts = self.clean["income"].value_counts()
            fig = self.make_fig()
            ax = fig.add_subplot(111)
            ax.bar([str(i) for i in counts.index], counts.values, color=[ACCENT, GREEN][:len(counts)])
            ax.set_title("Income distribution after cleaning")
            ax.set_xlabel("0: <=50K, 1: >50K")
            ax.set_ylabel("Records")
            self.style_ax(ax)
            fig.tight_layout()
            self.figure(fig)

    def visualization(self):
        self.heading("Data visualization", "Compare the original dataset with the cleaned dataset.")
        fig = self.make_fig((9, 3.3))
        a1, a2 = fig.subplots(1, 2)
        if "income" in self.df.columns:
            counts = self.df["income"].astype(str).value_counts()
            a1.bar(counts.index, counts.values, color=ACCENT)
            a1.set_title("Income before cleaning")
            a1.set_ylabel("Count")
            self.style_ax(a1)
        if "income" in self.clean.columns:
            counts = self.clean["income"].value_counts()
            a2.bar([str(i) for i in counts.index], counts.values, color=GREEN)
            a2.set_title("Income after cleaning")
            a2.set_xlabel("0: <=50K, 1: >50K")
            self.style_ax(a2)
        fig.tight_layout()
        self.figure(fig)

        missing_before = int(self.df.isin(["?"]).sum().sum())
        missing_after = int(self.clean.isnull().sum().sum())
        fig2 = self.make_fig((8, 3))
        ax = fig2.add_subplot(111)
        ax.bar(["Before cleaning", "After cleaning"],
               [missing_before, missing_after], color=[ORANGE, GREEN])
        ax.set_title("Missing values before and after cleaning")
        ax.set_ylabel("Missing values")
        self.style_ax(ax)
        fig2.tight_layout()
        self.figure(fig2)

        if "age" in self.df.columns:
            fig3 = self.make_fig((8, 3))
            ax = fig3.add_subplot(111)
            ages = pd.to_numeric(self.df["age"], errors="coerce").dropna()
            ax.hist(ages, bins=25, color=ACCENT, edgecolor=CARD)
            ax.set_title("Age distribution - original dataset")
            ax.set_xlabel("Age")
            ax.set_ylabel("Frequency")
            self.style_ax(ax)
            fig3.tight_layout()
            self.figure(fig3)

    def preprocessing(self):
        self.heading("Preprocessing workflow", "Summary of the data preparation steps.")
        steps = [
            ("01", "Create a clean copy", "Preserve the original dataset."),
            ("02", "Replace missing markers", "Convert '?' values into NaN."),
            ("03", "Remove duplicates", "Drop duplicate records."),
            ("04", "Handle missing categories", "Fill missing workclass, occupation, and native_country with Unknown."),
            ("05", "Encode target", "Convert income into 0 (<=50K) and 1 (>50K)."),
            ("06", "Separate x and y", "Keep input features separate from the target."),
            ("07", "Train-test split", "Use stratified splitting to preserve class proportions."),
            ("08", "Encode and scale", "OneHotEncoder for categorical columns and StandardScaler for numerical columns.")
        ]
        for number, title, desc in steps:
            row = self.card()
            row.pack(fill="x", padx=5, pady=5)
            ctk.CTkLabel(row, text=number, width=42, height=42, corner_radius=10,
                         fg_color=CARD_ALT, text_color=ACCENT,
                         font=ctk.CTkFont(size=13, weight="bold")).grid(
                             row=0, column=0, rowspan=2, padx=14, pady=11)
            ctk.CTkLabel(row, text=title, text_color=TEXT,
                         font=ctk.CTkFont(size=13, weight="bold")).grid(
                             row=0, column=1, sticky="sw", padx=0, pady=(11, 2))
            ctk.CTkLabel(row, text=desc, text_color=MUTED, wraplength=780,
                         justify="left", font=ctk.CTkFont(size=11)).grid(
                             row=1, column=1, sticky="nw", padx=(0, 12), pady=(0, 11))
            row.grid_columnconfigure(1, weight=1)

        summary = self.card()
        summary.pack(fill="x", padx=5, pady=12)
        missing = int(self.clean.isnull().sum().sum())
        ctk.CTkLabel(summary, text="CLEANED DATA SUMMARY", text_color=ACCENT,
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=15, pady=(13, 5))
        ctk.CTkLabel(summary,
                     text=f"Rows: {len(self.clean):,}\nColumns: {self.clean.shape[1]}\n"
                          f"Remaining NaN values: {missing}\n"
                          f"Remaining duplicates: {int(self.clean.duplicated().sum())}",
                     text_color=TEXT, justify="left",
                     font=ctk.CTkFont(size=12)).pack(anchor="w", padx=15, pady=(0, 13))

    def evaluation(self):
        self.heading("Models & evaluation", "Choose a model to inspect its test-set performance.")
        names = list(self.models)
        if not names:
            ctk.CTkLabel(self.body, text="No saved models found.", text_color=ORANGE).pack()
            return
        selector = self.card()
        selector.pack(fill="x", padx=5, pady=5)
        ctk.CTkLabel(selector, text="Select model", text_color=MUTED,
                     font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=15, pady=14)
        self.choice = ctk.StringVar(value=names[0])
        ctk.CTkOptionMenu(selector, values=names, variable=self.choice, width=230,
                          command=lambda _: self.render_results()).pack(side="left", padx=8, pady=11)
        self.results_area = ctk.CTkFrame(self.body, fg_color="transparent")
        self.results_area.pack(fill="both", expand=True)
        self.render_results()

    def render_results(self):
        for w in self.results_area.winfo_children():
            w.destroy()
        name = self.choice.get()
        result = self.results.get(name)
        if result is None:
            ctk.CTkLabel(self.results_area, text="No evaluation result for this model.",
                         text_color=ORANGE).pack()
            return
        class_one = result["report"].get("1", {})
        metrics = ctk.CTkFrame(self.results_area, fg_color="transparent")
        metrics.pack(fill="x", pady=5)
        for i in range(4):
            metrics.grid_columnconfigure(i, weight=1)
        items = [
            ("Accuracy", f'{result["accuracy"]:.2%}', "Overall correct predictions"),
            ("Precision · class 1", f'{class_one.get("precision", 0):.2%}', "Positive predictions that were correct"),
            ("Recall · class 1", f'{class_one.get("recall", 0):.2%}', "Actual positive cases identified"),
            ("F1-score · class 1", f'{class_one.get("f1-score", 0):.2%}', "Balance of precision and recall")
        ]
        for i, item in enumerate(items):
            self.metric(metrics, *item).grid(row=0, column=i, sticky="ew", padx=5)

        cm = result["confusion_matrix"]
        fig = self.make_fig((7.5, 3.5))
        ax = fig.add_subplot(111)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name} - Confusion Matrix", color=TEXT)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_xticks([0, 1], ["<=50K (0)", ">50K (1)"])
        ax.set_yticks([0, 1], ["<=50K (0)", ">50K (1)"])
        ax.tick_params(colors=MUTED)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="#102033", fontsize=13, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        self.figure(fig, self.results_area)

        box = self.card(self.results_area)
        box.pack(fill="x", padx=5, pady=8)
        ctk.CTkLabel(box, text="MODEL ACCURACY COMPARISON", text_color=ACCENT,
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=15, pady=(12, 0))
        fig2 = self.make_fig((8, 2.8))
        ax2 = fig2.add_subplot(111)
        model_names = list(self.results)
        scores = [self.results[n]["accuracy"] * 100 for n in model_names]
        bars = ax2.bar(model_names, scores, color=[ACCENT, GREEN, ORANGE][:len(scores)])
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Accuracy across trained models")
        self.style_ax(ax2)
        for bar, score in zip(bars, scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f"{score:.2f}%", ha="center", color=TEXT, fontsize=9)
        fig2.tight_layout()
        canvas = FigureCanvasTkAgg(fig2, master=box)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=9, pady=7)


if __name__ == "__main__":
    try:
        app = App(load_data())
        app.mainloop()
    except Exception as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Startup error", str(error))
        root.destroy()
