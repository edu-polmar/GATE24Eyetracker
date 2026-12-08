import json
import os
import sys

import numpy as np
from PyQt5.QtCore import QProcess, QProcessEnvironment, Qt, QUrl
from PyQt5.QtGui import QDesktopServices, QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from text_display import line_count, render_text_page
from trial_paths import trial_dir, trial_name

app_dir = os.path.dirname(os.path.abspath(__file__))
last_file = os.path.join(app_dir, 'last_settings.json')

config_file = os.path.join(app_dir, 'current_config.json')

DEFAULTS = {
    'participant': 'admin', #output video file name
    'text_language':'swedish_01',
    'folder': 'data',
    'text_file': 'texts/swedish_01.txt',
    'show_camera': False,
    'font_size': 44,
    'line_spacing': 110,
}

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Eye tracker - trial setup')
        self.resize(720, 640)
        self.proc = None

        saved = dict(DEFAULTS)
        try:
            with open(last_file, encoding='utf-8') as f:
                saved.update(json.load(f))
        except (OSError, ValueError):
            pass

        self.participant = QLineEdit(saved['participant'])
        self.language = QComboBox()
        self.language.setEditable(True)
        self.language.addItems(['swedish', 'english'])
        self.language.setCurrentText(saved['text_language'])

        self.text_file = QLineEdit(saved['text_file'])
        browse = QPushButton('Browse...')
        browse.clicked.connect(self.browse_text)
        text_row = QHBoxLayout()
        text_row.addWidget(self.text_file)
        text_row.addWidget(browse)

        self.folder = QLineEdit(saved['folder'])
        self.font_size = QSpinBox()
        self.font_size.setRange(20, 90)
        self.font_size.setValue(int(saved['font_size']))
        self.line_spacing = QSpinBox()
        self.line_spacing.setRange(60, 200)
        self.line_spacing.setValue(int(saved['line_spacing']))
        self.show_camera = QCheckBox('Show the camera image while reading (for testing)')
        self.show_camera.setChecked(bool(saved['show_camera']))

        self.file_label = QLabel()
        self.file_label.setStyleSheet('color: gray')

        form = QFormLayout()
        form.addRow('Participant', self.participant)
        form.addRow('Text language', self.language)
        form.addRow('Text file (.txt)', text_row)
        form.addRow('Base data folder', self.folder)
        form.addRow('Font siez (px)', self.font_size)
        form.addRow('Line spacing (px)', self.line_spacing)
        form.addRow('', self.show_camera)
        form.addRow('Files', self.file_label)

        self.preview_button = QPushButton('Preview text')
        self.preview_button.clicked.connect(self.preview)
        self.start_button = QPushButton('Start trial')
        self.start_button.clicked.connect(self.start)
        self.open_button = QPushButton('Open data folder')
        self.open_button.clicked.connect(self.open_folder)
        buttons = QHBoxLayout()
        buttons.addWidget(self.preview_button)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.open_button)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(QLabel('Log (what the session prints):'))
        layout.addWidget(self.log)

        self.participant.textChanged.connect(self.update_file_label)
        self.language.currentTextChanged.connect(self.update_file_label)
        self.folder.textChanged.connect(self.update_file_label)
        self.update_file_label()

    def collect(self):
        return {
            'participant': self.participant.text().strip(),
            'text_language': self.language.currentText().strip(),
            'folder': self.folder.text().strip() or 'data',
            'text_file': self.text_file.text().strip(),
            'show_camera': self.show_camera.isChecked(),
            'font_size': self.font_size.value(),
            'line_spacing': self.line_spacing.value(),
        }

    def trial_folder(self, s):
        return os.path.join(app_dir, trial_dir(s['folder'], s['participant'], s['text_language']))

    def data_path(self, s, suffix=''):
        return os.path.join(self.trial_folder(s), trial_name(s['participant'], s['text_language']) + suffix)

    def update_file_label(self):
        s = self.collect()
        try:
            folder = trial_dir(s['folder'], s['participant'], s['text_language']).replace(os.sep, '/')
        except ValueError:
            self.file_label.setText('participant / language contain characters that cannot be used in a folder name)')
            self.file_label.setStyleSheet('color: red')
            return
        name = trial_name(s['participant'], s['text_language'])
        self.file_label.setText(f'{folder}/{name}.mp4 .csv _calib.csv _layout.csv ...')
        self.file_label.setStyleSheet('color: gray')

    def check(self, s):
        if not s['participant']:
            return 'Enter a participant name.'
        if not s['text_language']:
            return 'Enter a text language.'
        try:
            trial_dir(s['folder'], s['participant'], s['text_language'])
        except ValueError as e:
            return str(e)
        if not s['text_file']:
            return 'Choose a text file.'
        if not os.path.isfile(s['text_file']):
            return f'The text file does not exist:\n{s['text_file']}'
        return None

    def browse_text(self):
        start = os.path.join(app_dir, 'texts')
        path, _= QFileDialog.getOpenFileName(self, 'Choose text file', start if os.path.isdir(start) else app_dir, 'Text files (*.txt)')

        if path:
            self.text_file.setText(path)

    def open_folder(self):
        s = self.collect()
        base = os.path.join(app_dir, s['folder'])
        candidates = []
        if self.check_names_ok(s):
            candidates = [self.trial_folder(s), os.path.join(base, s['participant'])]
        folder = next((c for c in candidates if os.path.isdir(c)), base)
        os.makedirs(folder, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def check_names_ok(self, s):
        try:
            trial_dir(s['folder'], s['participant'], s['text_language'])
            return True
        except ValueError:
            return False

    def preview(self):
        s = self.collect()
        error = self.check(s)
        if error:
            QMessageBox.warning(self, 'Preview', error)
            return
        try:
            page, _layout = render_text_page(s['text_file'], s['font_size'], s['line_spacing'])
            rows, fits = line_count(s['text_file'], s['font_size'], s['line_spacing'])
        except Exception as e:
            QMessageBox.critical(self, 'Preview failed', str(e))
            return

        rgb = np.ascontiguousarray(page[:, :, ::-1])
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaledToWidth(960, Qt.SmoothTransformation)

        dialog = QDialog(self)
        dialog.setWindowTitle('Preview (how it looks on a 1920x1080 screen)')
        box = QVBoxLayout(dialog)
        picture = QLabel()
        picture.setPixmap(pixmap)
        box.addWidget(picture)
        info = QLabel(f'{rows} rows needed, {fits} fit on the screen.')
        if rows > fits:
            info.setText(info.text() + ' THE TEXT IS TOO LONG - the end will be cut off.')
            info.setStyleSheet('color: red; font-weight: bold')
        box.addWidget(info)
        dialog.exec_()

    def start(self):
        s = self.collect()
        error = self.check(s)
        if error:
            QMessageBox.warning(self, 'Cannot start', error)
            return

        if os.path.exists(self.data_path(s, '.csv')):
            answer = QMessageBox.question(
                self, 'File already exist',
                f"Data for {trial_name(s['participant'], s['text_language'])} already exists\n"
                f"'{s['folder']}/{s['participant']}/{s['text_language']}'.\n"
                'Starting will overwrite it. Continue?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        with open(last_file, 'w', encoding='utf-8') as f:
            json.dump(s, f, indent=2)
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(s, f, indent =2)

        self.log.clear()
        self.log.appendPlainText(f"Starting trial {trial_name(s['participant'], s['text_language'])}...")
        self.start_button.setEnabled(False)

        env = QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONIOENCODING', 'utf-8')

        self.proc = QProcess(self)
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(app_dir)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.on_output)
        self.proc.finished.connect(self.on_finished)
        self.proc.start(sys.executable, ['-u', 'app.py', '--config', config_file])

    def on_output(self):
        text = bytes(self.proc.readAllStandardOutput()).decode('utf-8', errors='replace')
        self.log.appendPlainText(text.rstrip())

    def on_finished(self, exit_code, _exit_status):
        self.start_button.setEnabled(True)
        if exit_code == 0:
            self.log.appendPlainText('--- Session finished ---')
        else:
            self.log.appendPlainText(f'--- Session ended with an error (exit code {exit_code}). Read the lines above. ---')

    def closeEvent(self, event):
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            self.proc.kill()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())   