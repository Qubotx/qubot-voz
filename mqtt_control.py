import paho.mqtt.client as mqtt


class MQTTVoiceController:
    def __init__(self, broker="localhost", topic="qubot/voice_cmd"):
        self.broker = broker
        self.topic = topic
        self.voice_active = False
        self._client = mqtt.Client()
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, rc):
        print("Connected to MQTT with result code", rc)
        client.subscribe(self.topic)

    def _on_message(self, client, userdata, msg):
        payload = msg.payload.decode()
        print(f"[MQTT] Received: {payload}")
        if payload == "start":
            self.voice_active = True
        elif payload == "stop":
            self.voice_active = False

    def start(self):
        self._client.connect(self.broker, 1883, 60)
        self._client.loop_start()

    def stop(self):
        self._client.loop_stop()

    @property
    def is_active(self):
        return self.voice_active
