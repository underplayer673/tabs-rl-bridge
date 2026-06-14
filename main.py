"""UDP-сервер и простой контроллер для прототипа TABS RL Bridge."""

from __future__ import annotations

import argparse
import json
import math
import socket
import time
from typing import Any


class InputController:
    """Заглушка политики: идти к дальнему врагу, атаковать ближнего."""

    def __init__(
        self,
        enabled: bool,
        attack_distance: float,
        attack_interval: float,
    ) -> None:
        self.enabled = enabled
        self.attack_distance = attack_distance
        self.attack_interval = attack_interval
        self._forward_pressed = False
        self._last_attack_time = 0.0
        self._input = None

        if enabled:
            try:
                import pydirectinput
            except ImportError as error:
                raise SystemExit(
                    "Не найден PyDirectInput. Выполните: pip install -r requirements.txt"
                ) from error

            pydirectinput.PAUSE = 0.01
            self._input = pydirectinput

    def apply_policy(self, distance: float | None) -> None:
        """Замените тело метода вызовом PyTorch-модели после проверки моста."""
        if not self.enabled:
            return

        if distance is None:
            self._set_forward(False)
            return

        if distance > self.attack_distance:
            self._set_forward(True)
            return

        self._set_forward(False)
        now = time.monotonic()
        if now - self._last_attack_time >= self.attack_interval:
            self._input.click(button="left")
            self._last_attack_time = now

    def close(self) -> None:
        self._set_forward(False)

    def _set_forward(self, pressed: bool) -> None:
        if not self.enabled or pressed == self._forward_pressed:
            return

        if pressed:
            self._input.keyDown("w")
        else:
            self._input.keyUp("w")

        self._forward_pressed = pressed


def calculate_distance(packet: dict[str, Any]) -> float | None:
    """Вернуть расстояние до врага или None, если врагов нет."""
    if not packet.get("has_enemy"):
        return None

    return math.dist(
        (packet["player_x"], packet["player_y"], packet["player_z"]),
        (packet["enemy_x"], packet["enemy_y"], packet["enemy_z"]),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=5000, type=int)
    parser.add_argument(
        "--attack-distance",
        default=4.0,
        type=float,
        help="Дистанция перехода от движения к атаке.",
    )
    parser.add_argument(
        "--attack-interval",
        default=0.4,
        type=float,
        help="Минимальная пауза между кликами мыши.",
    )
    parser.add_argument(
        "--no-input",
        action="store_true",
        help="Только печатать телеметрию, не нажимать клавиши.",
    )
    parser.add_argument(
        "--max-packets",
        default=0,
        type=int,
        help="Завершиться после N пакетов; 0 означает работать постоянно.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    controller = InputController(
        enabled=not args.no_input,
        attack_distance=args.attack_distance,
        attack_interval=args.attack_interval,
    )

    received_packets = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_socket:
        udp_socket.bind((args.host, args.port))
        print(f"Слушаю UDP {args.host}:{args.port}. Остановка: Ctrl+C.", flush=True)

        try:
            while args.max_packets <= 0 or received_packets < args.max_packets:
                raw_packet, _sender = udp_socket.recvfrom(65535)

                try:
                    packet = json.loads(raw_packet.decode("utf-8"))
                    distance = calculate_distance(packet)
                except (KeyError, TypeError, ValueError, UnicodeDecodeError) as error:
                    print(
                        f"Пропущен некорректный пакет: {error}; raw={raw_packet!r}",
                        flush=True,
                    )
                    continue

                received_packets += 1
                if distance is None:
                    print(
                        f"#{packet.get('sequence', '?')}: враг не найден",
                        flush=True,
                    )
                else:
                    print(
                        f"#{packet.get('sequence', '?')}: расстояние = {distance:.3f}",
                        flush=True,
                    )

                controller.apply_policy(distance)
        except KeyboardInterrupt:
            print("\nОстановка.", flush=True)
        finally:
            controller.close()


if __name__ == "__main__":
    main()
