from __future__ import annotations

import sys

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .bots import create_bots
from .omok_game import OmokGame

STYLE = """
QWidget { color:#f4f1e8; font-family:"Malgun Gothic"; font-size:13px; }
QMainWindow, QWidget#root { background:#080d0b; }
QFrame#card { background:#121816; border:1px solid #28332e; border-radius:16px; }
QLabel#green { color:#48d49b; font-size:10px; font-weight:800; }
QLabel#title { font-family:"Batang"; font-size:30px; }
QLabel#player { font-family:"Batang"; font-size:22px; }
QLabel#muted { color:#8b9690; font-size:11px; }
QPushButton { min-height:38px; padding:0 16px; border-radius:9px;
 background:#242d29; border:1px solid #344039; }
QPushButton:hover { background:#303b35; }
QPushButton#primary { color:#062016; background:#49d39b; border-color:#49d39b; font-weight:800; }
QPushButton#ghost { color:#aeb7b2; background:transparent; }
QListWidget { background:transparent; border:none; color:#b9c0bc; }
QListWidget::item { padding:5px; border-bottom:1px solid #202923; }
QSlider::groove:horizontal { height:4px; background:#303a35; }
QSlider::handle:horizontal { width:15px; margin:-6px 0; border-radius:7px; background:#49d39b; }
"""


def coordinate(row: int, col: int) -> str:
    return f"{chr(ord('A') + col)}{15 - row}"


class BoardWidget(QWidget):
    move_requested = Signal(int, int)

    def __init__(self) -> None:
        super().__init__()
        self.game: OmokGame | None = None
        self.hover: tuple[int, int] | None = None
        self.interactive = True
        self.setMouseTracking(True)
        self.setMinimumSize(500, 500)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(650, 650)

    def geometry_data(self):
        side = min(self.width(), self.height()) - 12
        rect = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        pad = side * 0.06
        return rect, pad, (side - pad * 2) / 14

    def point_at(self, position):
        rect, pad, gap = self.geometry_data()
        col = round((position.x() - rect.left() - pad) / gap)
        row = round((position.y() - rect.top() - pad) / gap)
        if 0 <= row < 15 and 0 <= col < 15:
            x, y = rect.left() + pad + col * gap, rect.top() + pad + row * gap
            if abs(position.x() - x) < gap * 0.48 and abs(position.y() - y) < gap * 0.48:
                return row, col
        return None

    def mouseMoveEvent(self, event):
        self.hover = self.point_at(event.position())
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.interactive and self.game and not self.game.game_over and self.hover
            and self.game.board[self.hover[0]][self.hover[1]] is None
        ):
            self.move_requested.emit(*self.hover)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect, pad, gap = self.geometry_data()
        wood = QLinearGradient(rect.topLeft(), rect.bottomRight())
        wood.setColorAt(0, QColor("#e7bd70"))
        wood.setColorAt(1, QColor("#bb833d"))
        painter.setBrush(wood)
        painter.setPen(QPen(QColor("#5e421f"), 2))
        painter.drawRoundedRect(rect, 9, 9)
        left, top = rect.left() + pad, rect.top() + pad
        painter.setPen(QPen(QColor(55, 35, 15, 210), 1))
        for i in range(15):
            painter.drawLine(QPointF(left, top + i * gap), QPointF(left + 14 * gap, top + i * gap))
            painter.drawLine(QPointF(left + i * gap, top), QPointF(left + i * gap, top + 14 * gap))
        painter.setBrush(QColor("#39240e"))
        painter.setPen(Qt.PenStyle.NoPen)
        for row, col in ((3, 3), (3, 11), (7, 7), (11, 3), (11, 11)):
            painter.drawEllipse(QPointF(left + col * gap, top + row * gap), 3, 3)
        if not self.game:
            return
        for row, line in enumerate(self.game.board):
            for col, color in enumerate(line):
                if color:
                    self.draw_stone(painter, left + col * gap, top + row * gap, gap, color)
        if self.game.winning_line:
            win_pen = QPen(QColor("#49d39b"), max(3, gap * 0.12))
            win_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(win_pen)
            start, end = self.game.winning_line[0], self.game.winning_line[-1]
            painter.drawLine(
                QPointF(left + start[1] * gap, top + start[0] * gap),
                QPointF(left + end[1] * gap, top + end[0] * gap),
            )
        if self.game.moves:
            row, col = self.game.moves[-1].point
            painter.setBrush(QColor("#f25c4b"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(left + col * gap, top + row * gap), gap * .10, gap * .10)
        if self.hover and self.interactive and not self.game.game_over:
            row, col = self.hover
            if self.game.board[row][col] is None:
                painter.setOpacity(.38)
                self.draw_stone(painter, left + col * gap, top + row * gap, gap, self.game.turn)

    @staticmethod
    def draw_stone(painter, x, y, gap, color):
        radius = gap * .46
        gradient = QRadialGradient(QPointF(x - radius * .3, y - radius * .35), radius * 1.35)
        if color == "black":
            gradient.setColorAt(0, QColor("#737875"))
            gradient.setColorAt(.25, QColor("#272a28"))
            gradient.setColorAt(1, QColor("#020303"))
        else:
            gradient.setColorAt(0, QColor("#fff"))
            gradient.setColorAt(.7, QColor("#e8e6de"))
            gradient.setColorAt(1, QColor("#aaa99f"))
        painter.setBrush(gradient)
        painter.setPen(QPen(QColor(0, 0, 0, 80), .8))
        painter.drawEllipse(QPointF(x, y), radius, radius)


class PlayerCard(QFrame):
    def __init__(self, side: str, name: str) -> None:
        super().__init__()
        self.setObjectName("card")
        self.setFixedWidth(235)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 22, 20, 22)
        label = QLabel("BLACK · 흑" if side == "black" else "WHITE · 백")
        label.setObjectName("green")
        layout.addWidget(label)
        self.name = QLabel(name)
        self.name.setObjectName("player")
        self.name.setWordWrap(True)
        layout.addWidget(self.name)
        self.status = QLabel("대기 중")
        self.status.setObjectName("muted")
        layout.addStretch()
        layout.addWidget(self.status)

    def set_active(self, active: bool):
        self.status.setText("생각 중" if active else "대기 중")
        self.status.setStyleSheet("color:#49d39b;" if active else "color:#77817b;")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AI 오목 연구소")
        self.resize(1400, 900)
        self.game = OmokGame()
        self.bots = create_bots()
        self.names = {color: bot.name for color, bot in self.bots.items()}
        self.running = False
        self.timer = QTimer(self)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self.ai_move)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(28, 20, 28, 18)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        eyebrow = QLabel("LOCAL GOMOKU MATCH LAB")
        eyebrow.setObjectName("green")
        title_box.addWidget(eyebrow)
        title = QLabel("AI 오목 연구소")
        title.setObjectName("title")
        title_box.addWidget(title)
        header.addLayout(title_box)
        header.addStretch()
        self.badge = QLabel("●  준비됨")
        self.badge.setStyleSheet("padding:8px 14px; background:#121816; border-radius:14px;")
        header.addWidget(self.badge)
        outer.addLayout(header)

        match = QHBoxLayout()
        self.black_card = PlayerCard("black", self.names["black"])
        self.white_card = PlayerCard("white", self.names["white"])
        self.board = BoardWidget()
        self.board.game = self.game
        self.board.move_requested.connect(self.manual_move)
        match.addWidget(self.black_card)
        match.addWidget(self.board, 1)
        match.addWidget(self.white_card)
        outer.addLayout(match, 1)

        controls = QFrame()
        controls.setObjectName("card")
        row = QHBoxLayout(controls)
        self.new_button = QPushButton("새 대국")
        self.swap_button = QPushButton("흑·백 교체")
        self.swap_button.setObjectName("ghost")
        self.start_button = QPushButton("▶  대국 시작")
        self.start_button.setObjectName("primary")
        self.step_button = QPushButton("한 수 진행")
        row.addWidget(self.new_button)
        row.addWidget(self.swap_button)
        row.addWidget(self.start_button)
        row.addWidget(self.step_button)
        row.addStretch()
        row.addWidget(QLabel("착수 속도"))
        self.speed = QSlider(Qt.Orientation.Horizontal)
        self.speed.setRange(1, 20)
        self.speed.setValue(4)
        self.speed.setFixedWidth(160)
        row.addWidget(self.speed)
        self.speed_text = QLabel("0.4초")
        row.addWidget(self.speed_text)
        outer.addWidget(controls)

        lower = QHBoxLayout()
        history_card = QFrame()
        history_card.setObjectName("card")
        history_layout = QVBoxLayout(history_card)
        history_layout.addWidget(QLabel("최근 착수"))
        self.history = QListWidget()
        self.history.setMaximumHeight(120)
        history_layout.addWidget(self.history)
        lower.addWidget(history_card, 1)
        result_card = QFrame()
        result_card.setObjectName("card")
        result_layout = QVBoxLayout(result_card)
        status = QLabel("MATCH STATUS")
        status.setObjectName("green")
        result_layout.addWidget(status)
        self.result = QLabel("대국 대기")
        self.result.setObjectName("player")
        result_layout.addWidget(self.result)
        self.detail = QLabel("15×15 자유룰 · 먼저 5목을 만들면 승리")
        self.detail.setObjectName("muted")
        result_layout.addWidget(self.detail)
        lower.addWidget(result_card, 1)
        outer.addLayout(lower)

        self.new_button.clicked.connect(self.new_game)
        self.swap_button.clicked.connect(self.swap_sides)
        self.start_button.clicked.connect(self.toggle)
        self.step_button.clicked.connect(self.step)
        self.speed.valueChanged.connect(self.change_speed)
        self.refresh()

    def new_game(self):
        self.running = False
        self.timer.stop()
        self.game = OmokGame()
        self.board.game = self.game
        self.refresh()

    def swap_sides(self):
        self.bots["black"], self.bots["white"] = self.bots["white"], self.bots["black"]
        self.names["black"], self.names["white"] = self.names["white"], self.names["black"]
        self.black_card.name.setText(self.names["black"])
        self.white_card.name.setText(self.names["white"])
        self.new_game()

    def toggle(self):
        self.running = not self.running if not self.game.game_over else False
        self.timer.start() if self.running else self.timer.stop()
        self.refresh()

    def step(self):
        self.running = False
        self.timer.stop()
        self.ai_move()

    def ai_move(self):
        if self.game.game_over:
            self.running = False
            self.timer.stop()
            self.refresh()
            return
        self.game.play(*self.bots[self.game.turn].choose_move(self.game))
        if self.game.game_over:
            self.running = False
            self.timer.stop()
        self.refresh()

    def manual_move(self, row, col):
        self.running = False
        self.timer.stop()
        try:
            self.game.play(row, col)
        except ValueError as exc:
            QMessageBox.information(self, "착수할 수 없습니다", str(exc))
        self.refresh()

    def change_speed(self, value):
        self.timer.setInterval(value * 100)
        self.speed_text.setText(f"{value / 10:.1f}초")

    def refresh(self):
        self.board.interactive = not self.running
        self.board.update()
        self.black_card.set_active(self.running and self.game.turn == "black")
        self.white_card.set_active(self.running and self.game.turn == "white")
        self.history.clear()
        for move in reversed(self.game.moves[-14:]):
            stone = "●" if move.color == "black" else "○"
            self.history.addItem(
                f"{move.number:>3}   {stone}  {self.names[move.color]}   {coordinate(*move.point)}"
            )
        self.start_button.setText("Ⅱ  일시 정지" if self.running else "▶  대국 시작")
        if self.game.game_over:
            self.badge.setText("●  대국 종료")
            self.result.setText(self.game.result or "대국 종료")
            self.detail.setText(f"총 {len(self.game.moves)}수 · 승리한 오목을 초록색으로 표시")
        elif self.running:
            self.badge.setText("●  대국 진행 중")
            self.result.setText(f"{'흑' if self.game.turn == 'black' else '백'} 차례")
        else:
            self.badge.setText("●  일시 정지")
            self.result.setText(f"제 {len(self.game.moves)}수 · 대국 대기")


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("AI 오목 연구소")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
