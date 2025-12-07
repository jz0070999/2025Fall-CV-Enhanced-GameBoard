import asyncio, json, time

class GameLogic:
    def __init__(self, event_bus):
        self.event_bus = event_bus
        self.score = 0

        # Which game is currently active?
        # For now we default to charades since you’re actively working on it.
        self.active_game = "charades"   # "charades", "duck_hunt", or "none"

        # Charades round state
        self.current_card = None         # e.g. "WIZARD"
        self.charades_round_active = False
        self.charades_round_started_at = None
        self.charades_round_duration = 15.0  # seconds (not strictly enforced yet)

        # --- NEW: mapping from card -> allowed gesture labels (model outputs) ---
        # Normalize everything to UPPER for comparison.
        # You can tweak these sets if your model uses slightly different names.
        self.CARD_GESTURE_MAP = {
            "WIZARD": {"WIZARD"},
            "PIRATE": {"PIRATE"},
            "SHARK":  {"SHARK"},
            "KNIGHT": {"KNIGHT"},
            # Treat DEER and MOOSE as the same “antlers” gesture
            "DEER":   {"DEER", "MOOSE", "DEERANTLERS"},
            "MOOSE":  {"DEER", "MOOSE", "DEERANTLERS"},
        }

    async def start(self):
        print("[GameLogic] Starting game logic event listener...")

    async def handle_event(self, event):
        # Only process events that have been normalized by the orchestrator
        if event.get('source') != 'orchestrator':
            return  # avoids processing own events / raw module events

        module = event.get("module")
        if not module:
            return

        event_type = event.get("eventType")

        # Optional future: explicit game selection event
        if event_type == "game.select":
            await self._handle_game_select(event)
            return

        if module == "ocr":
            await self._handle_ocr_event(event)
        elif module == "eye":
            await self._handle_eye_event(event)
        elif module == "gesture":
            await self._handle_gesture_event(event)
        else:
            print(f"[GameLogic] Ignored event from module: {module}")

    # -----------------------------
    # Game selection / mode control
    # -----------------------------
    async def _handle_game_select(self, event):
        data = event.get("data", {}) or {}
        requested = (data.get("game") or "").lower()

        if requested not in ("charades", "duck_hunt", "none"):
            print(f"[GameLogic] Unknown game in game.select: {requested}")
            return

        self.active_game = requested
        # Reset per-game state if switching away from charades
        if requested != "charades":
            self._reset_charades_round()

        await self._publish_ui_update(
            f"Switched to game: {requested}",
            self.score
        )
        print(f"[GameLogic] Active game set to: {self.active_game}")

    # -----------------------------
    # OCR → Charades card handling
    # -----------------------------
    async def _handle_ocr_event(self, event):
        """
        OCR is used for the Card + Gesture game to detect the card text.
        In this version, OCR:
          - selects the card
          - starts a new Charades round
          - does NOT award points by itself
        """
        recognized_text = (
            event.get("recognizedText")
            or event.get("data", {}).get("recognizedText")
        )

        if not recognized_text:
            return

        recognized_text = str(recognized_text).strip().upper()

        # Treat any OCR event as "we're playing Charades now" unless overridden later.
        if self.active_game != "duck_hunt":
            self.active_game = "charades"

        # Start / reset a Charades round
        self.current_card = recognized_text
        self.charades_round_active = True
        self.charades_round_started_at = time.time()

        print(f"[GameLogic][Charades] New card recognized: {recognized_text}")
        await self._publish_ui_update(
            f"New card: {recognized_text} — act it out!",
            self.score
        )

    # -----------------------------
    # Eye tracking (duck hunt only)
    # -----------------------------
    async def _handle_eye_event(self, event):
        """
        Keep this available for Duck Hunt if/when you want to factor gaze into hits.
        For now, only process eye events while duck_hunt is active.
        """
        if self.active_game != "duck_hunt":
            return

        gaze_x = event.get("x")
        gaze_y = event.get("y")
        if gaze_x is None or gaze_y is None:
            return

        print(f"[GameLogic][DuckHunt] Eye event gaze at ({gaze_x}, {gaze_y})")

        # Example/placeholder logic; you can refine this later.
        if 0.4 < gaze_x < 0.6 and 0.4 < gaze_y < 0.6:
            self.score += 5
            print(f"[GameLogic][DuckHunt] Gaze event in center -> +5 points")
        await self._publish_ui_update(
            f"Gaze at ({gaze_x:.2f}, {gaze_y:.2f})",
            self.score
        )

    # -----------------------------
    # Gesture handling
    # -----------------------------
    async def _handle_gesture_event(self, event):
        """
        Gesture events currently come from the gesture detector module:
          module: "gesture"
          eventType: "gesture_detected"
          data: { gesture_type, confidence, hand_position: {x,y} }

        We split behavior by active game:
          - duck_hunt: FingerGun -> 'shot fired' (+10)
          - charades: only card-appropriate, HIGH-CONFIDENCE gestures
                      during an active round complete the round (+10)
        """
        data = event.get('data', {}) or {}
        gesture_type = data.get('gesture_type')
        confidence = float(data.get('confidence', 0))
        hand_position = data.get('hand_position', {}) or {}

        hp_x = float(hand_position.get('x', 0.0))
        hp_y = float(hand_position.get('y', 0.0))

        # Log raw gesture
        print(
            f"[GameLogic] Gesture detected: {gesture_type} "
            f"(confidence: {confidence:.2f}) at position ({hp_x:.2f}, {hp_y:.2f})"
        )

        # Route based on active game
        if self.active_game == "duck_hunt":
            await self._handle_duck_hunt_gesture(gesture_type, confidence, hp_x, hp_y)
        elif self.active_game == "charades":
            await self._handle_charades_gesture(gesture_type, confidence, hp_x, hp_y)
        else:
            # If active_game is "none" or something else, just log it.
            print(f"[GameLogic] Gesture ignored because active_game={self.active_game!r}")

    # --- Duck Hunt gesture logic (FingerGun only for now) ---
    async def _handle_duck_hunt_gesture(self, gesture_type, confidence, hp_x, hp_y):
        # Only care about high-confidence FingerGun for now
        if gesture_type == "FingerGun" and confidence > 0.82:
            self.score += 10
            print(f"[GameLogic][DuckHunt] SHOT FIRED, +10 points")
            await self._publish_ui_update(
                f"Shot fired! ({confidence*100:.0f}%)",
                self.score
            )
        elif gesture_type and gesture_type != 'None':
            # Other gestures in Duck Hunt are currently just informational
            print(f"[GameLogic][DuckHunt] Gesture recognized (ignored for scoring): {gesture_type}")
            await self._publish_ui_update(
                f"Gesture: {gesture_type}",
                self.score
            )

    # --- Charades gesture logic ---
    async def _handle_charades_gesture(self, gesture_type, confidence, hp_x, hp_y):
        """
        For Charades:
          - OCR sets self.current_card and starts a round.
          - Only gestures that are explicitly mapped to that card
            AND have high confidence (>= 0.82)
            AND are not FingerGun/None
            will complete the round and award +10.
        """
        if not self.charades_round_active:
            # No active round -> gestures are informational only (optional)
            if gesture_type and gesture_type != "None":
                await self._publish_ui_update(
                    f"Gesture: {gesture_type} ({confidence*100:.0f}%)",
                    self.score
                )
            return

        # Ignore non-gestures and FingerGun in Charades
        if not gesture_type or gesture_type == "None" or gesture_type == "FingerGun":
            return

        # Confidence gate
        if confidence < 0.82:
            return

        # Normalize for comparison
        card = (self.current_card or "").upper()
        gesture_norm = gesture_type.strip().upper()

        # Map MOOSE -> DEER internally if desired
        if card == "MOOSE":
            card_key = "MOOSE"
        else:
            card_key = card

        allowed = self.CARD_GESTURE_MAP.get(card_key)

        # If we have a mapping for this card, enforce it strictly
        if allowed is not None:
            if gesture_norm not in allowed:
                # Wrong gesture for this card -> ignore
                print(
                    f"[GameLogic][Charades] Gesture '{gesture_type}' "
                    f"does NOT match card '{card}' (allowed: {allowed}). Ignored."
                )
                return
        else:
            # If card not in map, safest behavior is: do NOT auto-complete.
            print(f"[GameLogic][Charades] No gesture map for card '{card}'. Gesture ignored.")
            return

        # At this point, we have: active round, high confidence, *and* card-matched gesture
        self.score += 10
        print(
            f"[GameLogic][Charades] SUCCESS: Gesture '{gesture_type}' "
            f"matches card '{card}' -> +10 points"
        )

        await self._publish_ui_update(
            f"Acted out {card} with gesture {gesture_type}! (+10)",
            self.score
        )

        # End the round; next OCR event will start a new one
        self._reset_charades_round()

    def _reset_charades_round(self):
        self.current_card = None
        self.charades_round_active = False
        self.charades_round_started_at = None

    # -----------------------------
    # UI update broadcaster
    # -----------------------------
    async def _publish_ui_update(self, message, score):
        """
        Send a simple UI update payload to the WebSocket bus.
        Duck Hunt and Charades overlays both already listen for
        messages from source='game_logic' and type='ui_update'.
        """
        payload = {
            "type": "ui_update",
            "timestamp": time.time(),
            "message": message,
            "score": score,
            "source": "game_logic"
        }
        await self.event_bus.publish(payload)