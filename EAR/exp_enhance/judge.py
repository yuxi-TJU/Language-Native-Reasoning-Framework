import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, 
    QHBoxLayout, QPushButton, QLabel, QTextEdit,
    QFileDialog, QStyle, QStyleFactory, QFrame
)
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QKeySequence, QShortcut, QPalette, QColor, QFont
import markdown2
from rall.agent.chunk import KnowledgeSegment, KnowledgeID
from rall import set_connection

class ModernButton(QPushButton):
    def __init__(self, text: str, parent=None, primary: bool = False):
        super().__init__(text, parent)
        self.setMinimumHeight(40)
        self.setFont(QFont("Segoe UI", 10))
        
        if primary:
            self.setProperty("class", "primary")
        else:
            self.setProperty("class", "secondary")

class ModernFrame(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setProperty("class", "modern-frame")

class MarkdownJudge(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Document Judge")
        self.setMinimumSize(QSize(1000, 800))
        
        # Initialize variables
        self.docs_ids: List[str] = []
        self.current_index: int = 0
        self.decisions: Dict[str, bool] = {}
        self.input_file: Optional[str] = None
        self.decision_file: Optional[str] = None
        
        # Initialize database connection and segment
        self.conn = set_connection()
        self.segment = KnowledgeSegment(self.conn)
        self.segment.load()
        
        # Setup UI
        self.setup_ui()
        self.setup_style()
        
    def setup_style(self):
        """Setup modern style"""
        self.setStyle(QStyleFactory.create("Fusion"))
        
        # Set dark theme colors
        dark_palette = QPalette()
        dark_palette.setColor(QPalette.ColorRole.Window, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.ColorRole.WindowText, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.Base, QColor(35, 35, 35))
        dark_palette.setColor(QPalette.ColorRole.AlternateBase, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.ToolTipText, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.Text, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.Button, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.ColorRole.ButtonText, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.Link, QColor(42, 130, 218))
        dark_palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
        dark_palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
        
        self.setPalette(dark_palette)
        
        # Set stylesheet
        self.setStyleSheet("""
            QMainWindow {
                background-color: #353535;
            }
            QTextEdit {
                background-color: #2b2b2b;
                color: #ffffff;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 10px;
                font-family: 'Segoe UI', sans-serif;
                font-size: 12pt;
            }
            QPushButton {
                border: none;
                border-radius: 4px;
                padding: 8px 15px;
                font-weight: bold;
            }
            QPushButton[class="primary"] {
                background-color: #2a82da;
                color: white;
            }
            QPushButton[class="primary"]:hover {
                background-color: #3292ea;
            }
            QPushButton[class="secondary"] {
                background-color: #454545;
                color: white;
            }
            QPushButton[class="secondary"]:hover {
                background-color: #555555;
            }
            QPushButton:disabled {
                background-color: #666666;
                color: #999999;
            }
            QLabel {
                color: #ffffff;
                font-family: 'Segoe UI', sans-serif;
                font-size: 11pt;
            }
            QFrame[class="modern-frame"] {
                background-color: #2b2b2b;
                border-radius: 8px;
                padding: 10px;
            }
        """)
    
    def setup_ui(self):
        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # Top bar with file selections
        # Input file selection
        input_bar = QHBoxLayout()
        self.input_label = QLabel("Input file: Not selected")
        input_bar.addWidget(self.input_label)
        
        self.load_input_button = ModernButton("Load Input JSON", primary=False)
        self.load_input_button.clicked.connect(self.load_input_file)
        input_bar.addWidget(self.load_input_button)
        
        layout.addLayout(input_bar)
        
        # Decision file selection
        decision_bar = QHBoxLayout()
        self.decision_label = QLabel("Decision file: Not selected")
        decision_bar.addWidget(self.decision_label)
        
        self.load_decision_button = ModernButton("Load Decision JSON", primary=False)
        self.load_decision_button.clicked.connect(self.load_decision_file)
        decision_bar.addWidget(self.load_decision_button)
        
        layout.addLayout(decision_bar)
        
        # Navigation info
        self.nav_label = QLabel()
        self.nav_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.nav_label)
        
        # Markdown display frame
        display_frame = ModernFrame()
        display_layout = QVBoxLayout(display_frame)
        
        self.markdown_display = QTextEdit()
        self.markdown_display.setReadOnly(True)
        display_layout.addWidget(self.markdown_display)
        
        layout.addWidget(display_frame)
        
        # Navigation and decision buttons
        button_layout = QHBoxLayout()
        
        # Navigation buttons
        nav_group = QHBoxLayout()
        self.prev_button = ModernButton("← Previous")
        self.prev_button.clicked.connect(self.prev_document)
        nav_group.addWidget(self.prev_button)
        
        self.next_button = ModernButton("Next →")
        self.next_button.clicked.connect(self.next_document)
        nav_group.addWidget(self.next_button)
        
        button_layout.addLayout(nav_group)
        button_layout.addStretch()
        
        # Decision buttons
        decision_group = QHBoxLayout()
        self.keep_button = ModernButton("Keep (Y)", primary=True)
        self.keep_button.clicked.connect(lambda: self.make_decision(True))
        decision_group.addWidget(self.keep_button)
        
        self.reject_button = ModernButton("Reject (N)", primary=True)
        self.reject_button.clicked.connect(lambda: self.make_decision(False))
        decision_group.addWidget(self.reject_button)
        
        button_layout.addLayout(decision_group)
        
        layout.addLayout(button_layout)
        
        # Setup shortcuts
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, self.prev_document)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, self.next_document)
        QShortcut(QKeySequence(Qt.Key.Key_Y), self, lambda: self.make_decision(True))
        QShortcut(QKeySequence(Qt.Key.Key_N), self, lambda: self.make_decision(False))
    
    def load_input_file(self):
        """Load docs_ids from a JSON file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Input JSON file",
            str(Path("results")),
            "JSON files (*.json)"
        )
        
        if not file_path:
            return
            
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        self.docs_ids = list(data.keys())
        self.input_file = file_path
        self.input_label.setText(f"Input file: {Path(file_path).name}")
        
        # If we don't have a decision file yet, create a default one
        if not self.decision_file:
            self.decision_file = str(Path(file_path).parent / 'judge_decisions.json')
            self.decision_label.setText(f"Decision file: {Path(self.decision_file).name}")
            
        self.current_index = 0
        self.load_current_document()
        
    def load_decision_file(self):
        """Load previous decisions from a JSON file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Decision JSON file",
            str(Path("results")),
            "JSON files (*.json)"
        )
        
        if not file_path:
            return
            
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                if isinstance(data, dict) and 'decisions' in data:
                    self.decisions = data['decisions']
                    self.decision_file = file_path
                    self.decision_label.setText(f"Decision file: {Path(file_path).name}")
                    
                    # If we have docs_ids loaded, find the first undecided document
                    if self.docs_ids:
                        for i, docs_id in enumerate(self.docs_ids):
                            if docs_id not in self.decisions:
                                self.current_index = i
                                break
                        self.load_current_document()
                else:
                    self.decision_label.setText("Decision file: Invalid format")
        except Exception as e:
            self.decision_label.setText("Decision file: Error loading file")
    
    def update_nav_label(self):
        if not self.docs_ids:
            self.nav_label.setText("No documents loaded")
            return
            
        total = len(self.docs_ids)
        current = self.current_index + 1
        decided = len(self.decisions)
        kept = sum(1 for keep in self.decisions.values() if keep)
        self.nav_label.setText(
            f"Document {current}/{total} | "
            f"Decided: {decided}/{total} | "
            f"Kept: {kept}"
        )
    
    def load_current_document(self):
        if not self.docs_ids:
            self.markdown_display.setPlainText("No documents to display")
            return
            
        docs_id = self.docs_ids[self.current_index]
        
        # Get the markdown content
        knowledge_id = KnowledgeID(docs_id, 'preparation', 'null')
        markdown_content = self.segment[knowledge_id]
        
        # Convert markdown to HTML
        html_content = markdown2.markdown(markdown_content)
        self.markdown_display.setHtml(html_content)
        
        # Update navigation label
        self.update_nav_label()
        
        # Update button states
        self.prev_button.setEnabled(self.current_index > 0)
        self.next_button.setEnabled(self.current_index < len(self.docs_ids) - 1)
    
    def prev_document(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.load_current_document()
    
    def next_document(self):
        if self.current_index < len(self.docs_ids) - 1:
            self.current_index += 1
            self.load_current_document()
    
    def make_decision(self, keep: bool):
        if not self.docs_ids:
            return
            
        current_docs_id = self.docs_ids[self.current_index]
        self.decisions[current_docs_id] = keep
        
        # Save decisions
        self.save_decisions()
        
        # Move to next document if available
        if self.current_index < len(self.docs_ids) - 1:
            self.next_document()
        else:
            self.update_nav_label()
    
    def save_decisions(self):
        """Save decisions to the designated JSON file"""
        if not self.decision_file:
            return
            
        with open(self.decision_file, 'w') as f:
            json.dump({
                'decisions': self.decisions,
                'kept_docs': [docs_id for docs_id, keep in self.decisions.items() if keep]
            }, f, indent=2)
    
    def closeEvent(self, event):
        """Save decisions when closing the application"""
        self.save_decisions()
        self.conn.close()
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = MarkdownJudge()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()