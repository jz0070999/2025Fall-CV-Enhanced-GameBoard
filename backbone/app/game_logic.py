import asyncio, json, time

class GameLogic:
    def __init__(self, event_bus):
        self.event_bus = event_bus
        self.score = 0

    async def start(self):
        print("[GameLogic] Starting game logic event listener...")

    async def handle_event(self, event):
        if event.get('source') != 'orchestrator':
            return  # avoids processing own events

        module = event.get("module")

        if not module:
            return
        if module == "ocr":
            await self._handle_ocr_event(event)
        elif module == "eye":
            await self._handle_eye_event(event)
        elif module == "gesture":
            await self._handle_gesture_event(event)
        else:
            print(f"[GameLogic] Ignored event from module: {module}")

    async def _handle_ocr_event(self, event):
        recognized_text = event.get("recognizedText") or event.get("data", {}).get("recognizedText")
        if recognized_text:
            self.score += 10
            print(f"[GameLogic] OCR event recognized: {recognized_text} -> +10 points")
            await self._publish_ui_update(f"Recognized card: {recognized_text}", self.score)

    async def _handle_eye_event(self, event):
        gaze_x = event.get("x")
        gaze_y = event.get("y")
        if gaze_x is not None and gaze_y is not None:
            print(f"[GameLogic] Eye event gaze at ({gaze_x}, {gaze_y})")
            if 0.4 < gaze_x < 0.6 and 0.4 < gaze_y < 0.6:
                self.score += 5
                print(f"[GameLogic] Gaze event at ({gaze_x}, {gaze_y})")
            await self._publish_ui_update(f"Gaze at ({gaze_x:.2f}, {gaze_y:.2f})", self.score)

    async def _handle_gesture_event(self, event):
        data = event.get('data', {})
        
        gesture_type = data.get('gesture_type')
        confidence = data.get('confidence', 0)
        hand_position = data.get('hand_position', {})
        
        print(f"[GameLogic] Gesture detected: {gesture_type} "
              f"(confidence: {confidence:.2f}) at position "
              f"({hand_position.get('x', 0):.2f}, {hand_position.get('y', 0):.2f})")
        
        # Process the gesture
        if gesture_type == 'FingerGun' and confidence > 0.82:
            self.score += 10
            print(f"[GameLogic] SHOT FIRED, +10 points")
            await self._publish_ui_update(
                f"Shot fired! ({confidence*100:.0f}%)", 
                self.score
            )
        elif gesture_type and gesture_type != 'None': # Will need to change to accomodate other game (all non gun gestures come from other game)
            self.score += 5
            print(f"[GameLogic] Gesture recognized: {gesture_type}")
            await self._publish_ui_update(
                f"Gesture: {gesture_type}", 
                self.score
            )

    async def _publish_ui_update(self, message, score):
        payload = {
            "type": "ui_update",
            "timestamp": time.time(),
            "message": message,
            "score": score,
            "source": "game_logic"
        }
        await self.event_bus.publish(payload)