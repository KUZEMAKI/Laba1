"""Окно Tkinter для работы с сервисом (ЛР4)."""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk

from src.desktop.client import ApiClient, ApiError

DEFAULT_PREDICT_FIELDS = {
    "site_country": "mexico",
    "lat_wgs84": "19.43",
    "lon_wgs84": "-99.13",
    "upstream_basin_area": "9180.0",
    "obs_date": "2021-12-01",
    "site_name": "Rio Lerma at station",
    "obs_time": "12:00",
}

FLOAT_FIELDS = {"lat_wgs84", "lon_wgs84", "upstream_basin_area"}


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Клиент сервиса GRQA DOC")
        self.geometry("760x620")
        self.client = ApiClient()
        self.results: queue.Queue = queue.Queue()
        self.buttons: list[tk.Button] = []
        self.entries: dict[str, tk.Entry] = {}

        self._build_ui()
        self.after(100, self._poll)

    def _build_ui(self) -> None:
        frame_fields = tk.LabelFrame(self, text="Поля для /predict")
        frame_fields.pack(fill="x", padx=10, pady=6)

        for row, (name, default) in enumerate(DEFAULT_PREDICT_FIELDS.items()):
            tk.Label(frame_fields, text=name, anchor="w", width=20).grid(
                row=row, column=0, sticky="w", padx=6, pady=2
            )
            entry = tk.Entry(frame_fields, width=60)
            entry.insert(0, default)
            entry.grid(row=row, column=1, sticky="we", padx=6, pady=2)
            self.entries[name] = entry
        frame_fields.columnconfigure(1, weight=1)

        frame_group = tk.Frame(self)
        frame_group.pack(fill="x", padx=10, pady=4)
        tk.Label(frame_group, text="Группа (для Stats)", width=20, anchor="w").pack(
            side="left"
        )
        self.group_entry = tk.Entry(frame_group, width=30)
        self.group_entry.insert(0, "mexico")
        self.group_entry.pack(side="left", fill="x", expand=True)

        frame_buttons = tk.Frame(self)
        frame_buttons.pack(fill="x", padx=10, pady=6)
        for text, command in (
            ("Health", self.on_health),
            ("Stats", self.on_stats),
            ("Top Features", self.on_top),
            ("Predict", self.on_predict),
        ):
            btn = tk.Button(frame_buttons, text=text, command=command, width=12)
            btn.pack(side="left", padx=4)
            self.buttons.append(btn)

        frame_output = tk.Frame(self)
        frame_output.pack(fill="both", expand=True, padx=10, pady=6)
        self.output = tk.Text(frame_output, height=12, wrap="word")
        scroll = tk.Scrollbar(frame_output, command=self.output.yview)
        self.output.configure(yscrollcommand=scroll.set)
        self.output.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.status = tk.Label(self, text="Готово", anchor="w")
        self.status.pack(fill="x", padx=10, pady=(0, 8))

    def _set_buttons(self, state: str) -> None:
        for btn in self.buttons:
            btn.config(state=state)

    def _show_error(self, message: str, status: str = "Ошибка") -> None:
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, message)
        self.status.config(text=status)

    def _start_request(self, call) -> None:
        self._set_buttons("disabled")
        self.status.config(text="Запрос отправлен")
        threading.Thread(target=self._run_call, args=(call,), daemon=True).start()

    def _run_call(self, call) -> None:
        try:
            self.results.put(("ok", call()))
        except ApiError as exc:
            self.results.put(("error", str(exc)))
        except Exception as exc:  # noqa: BLE001
            self.results.put(("error", f"Неожиданная ошибка: {exc}"))

    def _poll(self) -> None:
        while not self.results.empty():
            kind, payload = self.results.get()
            if kind == "ok":
                text = json.dumps(payload, ensure_ascii=False, indent=2)
                self.output.delete("1.0", tk.END)
                self.output.insert(tk.END, text)
                self.status.config(text="Сервер отвечает")
            else:
                self._show_error(str(payload), status="Ошибка")
            self._set_buttons("normal")
        self.after(100, self._poll)

    def _optional(self, name: str):
        value = self.entries[name].get().strip()
        return None if value == "" else value

    def _parse_float(self, name: str, optional: bool = False) -> float | None:
        value = self.entries[name].get().strip()
        if value == "":
            if optional:
                return None
            raise ValueError("could not convert string to float")
        try:
            return float(value)
        except ValueError:
            raise ValueError("could not convert string to float") from None

    def on_health(self) -> None:
        self._start_request(self.client.health)

    def on_stats(self) -> None:
        name = self.group_entry.get().strip()
        if not name:
            self._show_error("Введите имя группы", status="Введите имя группы")
            return
        self._start_request(lambda: self.client.group_stats(name))

    def on_top(self) -> None:
        self._start_request(lambda: self.client.top_features(10))

    def on_predict(self) -> None:
        try:
            lat = self._parse_float("lat_wgs84")
            lon = self._parse_float("lon_wgs84")
            area = self._parse_float("upstream_basin_area", optional=True)
        except ValueError as exc:
            self._show_error(f"Неверный ввод: {exc}", status="Неверный ввод")
            return

        payload = {
            "site_country": self.entries["site_country"].get().strip(),
            "lat_wgs84": lat,
            "lon_wgs84": lon,
            "upstream_basin_area": area,
            "obs_date": self.entries["obs_date"].get().strip(),
            "site_name": self.entries["site_name"].get().strip(),
            "obs_time": self._optional("obs_time"),
        }
        self._start_request(lambda: self.client.predict(payload))


def main() -> None:
    App().mainloop()


if __name__ == "__main__":
    main()
