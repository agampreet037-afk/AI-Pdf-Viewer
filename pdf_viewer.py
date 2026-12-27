import tkinter as tk
from tkinter import filedialog
import fitz
from PIL import Image, ImageTk


class PDFViewer:

    def __init__(self, root):
        self.root = root
        self.root.title("AI PDF Controller")
        self.root.geometry("1000x750")
        self.root.configure(bg="#202020")

        self.doc = None
        self.page_number = 0
        self.photo = None

        # Top toolbar
        toolbar = tk.Frame(root, bg="#303030")
        toolbar.pack(fill="x", pady=5)

        tk.Button(
            toolbar,
            text="Open PDF",
            command=self.open_pdf
        ).pack(side="left", padx=10, pady=5)

        tk.Button(
            toolbar,
            text="Previous",
            command=self.previous_page
        ).pack(side="left", padx=5)

        tk.Button(
            toolbar,
            text="Next",
            command=self.next_page
        ).pack(side="left", padx=5)

        # Page counter
        self.page_label = tk.Label(
            toolbar,
            text="No PDF opened",
            bg="#303030",
            fg="white",
            font=("Arial", 12)
        )
        self.page_label.pack(side="right", padx=20)

        # PDF display area
        self.canvas = tk.Canvas(
            root,
            bg="#404040",
            highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)

        # Keyboard controls
        self.root.bind("<Right>", lambda event: self.next_page())
        self.root.bind("<Left>", lambda event: self.previous_page())

    def open_pdf(self):
        path = filedialog.askopenfilename(
            filetypes=[("PDF Files", "*.pdf")]
        )

        if path:
            self.doc = fitz.open(path)
            self.page_number = 0
            self.show_page()

    def show_page(self):
        if self.doc is None:
            return

        page = self.doc.load_page(self.page_number)

        # Render PDF page as an image
        pix = page.get_pixmap(
            matrix=fitz.Matrix(1.5, 1.5),
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        # Fit page inside window
        max_width = self.canvas.winfo_width()
        max_height = self.canvas.winfo_height()

        if max_width <= 1 or max_height <= 1:
            max_width = 950
            max_height = 650

        image.thumbnail((max_width - 40, max_height - 40))

        self.photo = ImageTk.PhotoImage(image)

        self.canvas.delete("all")

        self.canvas.create_image(
            max_width // 2,
            max_height // 2,
            image=self.photo,
            anchor="center"
        )

        self.page_label.config(
            text=f"Page {self.page_number + 1} / {len(self.doc)}"
        )

    def next_page(self):
        if self.doc and self.page_number < len(self.doc) - 1:
            self.page_number += 1
            self.show_page()

    def previous_page(self):
        if self.doc and self.page_number > 0:
            self.page_number -= 1
            self.show_page()


# Run application
root = tk.Tk()
app = PDFViewer(root)
root.mainloop()
