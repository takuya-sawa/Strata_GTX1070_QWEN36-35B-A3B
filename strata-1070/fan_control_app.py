#!/usr/bin/python3
"""1070FAN Control: apply a temperature-based NVIDIA GPU fan curve."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk

from fan_control_core import DEFAULT_CURVE, parse_curve, target_for_temperature


CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "1070fan-control"
CONFIG_FILE = CONFIG_DIR / "curve.json"
POLL_INTERVAL_MS = 3000
FAILSAFE_PERCENT = 100


class FanControlError(RuntimeError):
    pass


def read_gpu_status():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,fan.speed",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=4,
    )
    fields = [field.strip() for field in result.stdout.splitlines()[0].split(",")]
    temperature = int(fields[0])
    fan_field = fields[1].replace("%", "").strip()
    fan_speed = int(fan_field) if fan_field.isdigit() else None
    return temperature, fan_speed


def assign_nvidia(attribute, value):
    try:
        result = subprocess.run(
            ["nvidia-settings", "--assign", f"{attribute}={value}"],
            capture_output=True,
            text=True,
            timeout=4,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FanControlError(f"NVIDIA制御コマンドを実行できません: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise FanControlError(detail or f"nvidia-settings failed ({result.returncode})")


def load_saved_curve():
    if not CONFIG_FILE.exists():
        return DEFAULT_CURVE
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        points = data["curve"]
        return parse_curve(",".join(f"{temperature}:{percent}" for temperature, percent in points))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"保存済みカーブを読み込めません: {exc}") from exc


def save_curve(curve):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps({"curve": curve}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(CONFIG_FILE)


class FanControlWindow(Gtk.Window):
    def __init__(self):
        super().__init__(title="1070FAN Control")
        self.set_border_width(14)
        self.set_default_size(520, 300)
        self.set_resizable(False)

        self.active = False
        self.last_target = None
        self.config_warning = None
        try:
            self.curve = load_saved_curve()
        except ValueError as exc:
            self.curve = DEFAULT_CURVE
            self.config_warning = f"保存済みカーブを読めないため初期値を使用します: {exc}"

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.add(box)

        title = Gtk.Label()
        title.set_markup("<big><b>GTX 1070 Fan Control</b></big>")
        title.set_xalign(0)
        box.pack_start(title, False, False, 0)

        self.status_label = Gtk.Label(label="状態: NVIDIA自動制御")
        self.status_label.set_xalign(0)
        box.pack_start(self.status_label, False, False, 0)

        self.reading_label = Gtk.Label(label="GPU温度 / ファン回転数: 読み込み中")
        self.reading_label.set_xalign(0)
        box.pack_start(self.reading_label, False, False, 0)

        curve_label = Gtk.Label(label="温度℃:ファン% (カンマ区切り)")
        curve_label.set_xalign(0)
        box.pack_start(curve_label, False, False, 0)

        self.curve_entry = Gtk.Entry()
        self.curve_entry.set_text(",".join(f"{t}:{p}" for t, p in self.curve))
        box.pack_start(self.curve_entry, False, False, 0)

        self.message_label = Gtk.Label(
            label=self.config_warning or "低温時も最低30%で回し、85℃で100%にします。"
        )
        self.message_label.set_xalign(0)
        self.message_label.set_line_wrap(True)
        box.pack_start(self.message_label, False, False, 0)

        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        box.pack_start(buttons, False, False, 0)

        self.start_button = Gtk.Button(label="カーブ制御を開始")
        self.start_button.connect("clicked", self.on_start)
        buttons.pack_start(self.start_button, True, True, 0)

        self.auto_button = Gtk.Button(label="NVIDIA自動に戻す")
        self.auto_button.set_sensitive(False)
        self.auto_button.connect("clicked", self.on_restore_auto)
        buttons.pack_start(self.auto_button, True, True, 0)

        save_button = Gtk.Button(label="カーブを保存")
        save_button.connect("clicked", self.on_save)
        buttons.pack_start(save_button, True, True, 0)

        box.pack_start(
            Gtk.Label(
                label="終了時は自動制御へ戻します。センサー異常時は100%にします。",
                xalign=0,
            ),
            False,
            False,
            0,
        )

        self.connect("delete-event", self.on_close)
        GLib.timeout_add(POLL_INTERVAL_MS, self.poll)
        self.poll()

    def show_error(self, message):
        dialog = Gtk.MessageDialog(
            transient_for=self,
            flags=Gtk.DialogFlags.MODAL,
            message_type=Gtk.MessageType.ERROR,
            buttons=Gtk.ButtonsType.OK,
            text="1070FAN Control",
        )
        dialog.format_secondary_text(message)
        dialog.run()
        dialog.destroy()

    def current_curve(self):
        curve = parse_curve(self.curve_entry.get_text())
        self.curve = curve
        return curve

    def on_save(self, _button):
        try:
            save_curve(self.current_curve())
            self.message_label.set_text(f"保存しました: {CONFIG_FILE}")
        except (ValueError, OSError) as exc:
            self.show_error(str(exc))

    def on_start(self, _button):
        try:
            curve = self.current_curve()
            temperature, _fan_speed = read_gpu_status()
            target = target_for_temperature(curve, temperature)
            assign_nvidia("[gpu:0]/GPUFanControlState", 1)
            assign_nvidia("[fan:0]/GPUTargetFanSpeed", target)
        except (ValueError, OSError, subprocess.SubprocessError, IndexError, FanControlError) as exc:
            restore_error = None
            try:
                assign_nvidia("[gpu:0]/GPUFanControlState", 0)
            except FanControlError as restore_exc:
                restore_error = restore_exc
            detail = f"{exc}"
            if restore_error is not None:
                detail += f"\nNVIDIA自動制御への復帰にも失敗しました: {restore_error}"
            self.show_error(
                f"ファン制御を開始できませんでした。\n{detail}\n\n"
                "X11でNVIDIAの手動ファン制御が有効か確認してください。"
            )
            return

        self.active = True
        self.last_target = target
        self.start_button.set_sensitive(False)
        self.curve_entry.set_sensitive(False)
        self.auto_button.set_sensitive(True)
        self.message_label.set_text(
            "カーブ制御中です。手動制御を止めるとNVIDIA自動制御に戻ります。"
        )
        self.poll()

    def on_restore_auto(self, _button):
        try:
            self.restore_auto()
        except FanControlError as exc:
            self.show_error(f"NVIDIA自動制御へ戻せませんでした。\n{exc}")

    def restore_auto(self):
        assign_nvidia("[gpu:0]/GPUFanControlState", 0)
        self.active = False
        self.last_target = None
        self.start_button.set_sensitive(True)
        self.curve_entry.set_sensitive(True)
        self.auto_button.set_sensitive(False)
        self.status_label.set_text("状態: NVIDIA自動制御")
        self.message_label.set_text("NVIDIAの自動ファン制御に戻しました。")

    def poll(self):
        try:
            temperature, fan_speed = read_gpu_status()
            fan_text = "取得不可" if fan_speed is None else f"{fan_speed}%"
            self.reading_label.set_text(
                f"GPU温度: {temperature}℃    NVIDIA報告ファン速度: {fan_text}"
            )
            if self.active:
                target = target_for_temperature(self.curve, temperature)
                if target != self.last_target:
                    assign_nvidia("[fan:0]/GPUTargetFanSpeed", target)
                    self.last_target = target
                self.status_label.set_text(f"状態: カーブ制御中 (目標 {target}%)")
        except (OSError, ValueError, subprocess.SubprocessError, IndexError, FanControlError) as exc:
            if self.active:
                try:
                    assign_nvidia("[fan:0]/GPUTargetFanSpeed", FAILSAFE_PERCENT)
                    self.last_target = FAILSAFE_PERCENT
                    self.status_label.set_text("状態: センサー異常 - 安全のため100%")
                    self.message_label.set_text(str(exc))
                except FanControlError as control_error:
                    try:
                        self.restore_auto()
                    except FanControlError as restore_error:
                        self.message_label.set_text(
                            f"ファン制御エラー: {control_error}; 自動復帰失敗: {restore_error}"
                        )
                    else:
                        self.message_label.set_text(
                            f"安全制御に失敗したため自動制御へ戻しました: {control_error}"
                        )
            else:
                self.reading_label.set_text(f"GPU状態を取得できません: {exc}")
        return True

    def on_close(self, _window, _event):
        if self.active:
            try:
                self.restore_auto()
            except FanControlError as exc:
                self.show_error(f"終了前にNVIDIA自動制御へ戻せませんでした。\n{exc}")
        Gtk.main_quit()
        return False


def main():
    if os.environ.get("DISPLAY") is None:
        print("1070FAN Control requires an active X11 desktop.", file=sys.stderr)
        return 1

    window = FanControlWindow()

    def stop(_signum, _frame):
        Gtk.main_quit()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        window.show_all()
        Gtk.main()
    finally:
        if window.active:
            try:
                window.restore_auto()
            except FanControlError as exc:
                print(f"Failed to restore NVIDIA auto fan control: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
