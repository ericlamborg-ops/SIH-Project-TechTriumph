from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import random, time
import numpy as np
from joblib import load
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app)

model = load('ttc_model.joblib')

def generate_sensor_data():
    train_present = random.choice([True, False, False])
    headway = random.uniform(20, 500) if train_present else random.uniform(200,800)
    speed = random.uniform(20,100) if train_present else random.uniform(30,80)
    priority = random.choice([1,0]) if train_present else 0
    hist_delay = random.uniform(0,15)
    hour = time.localtime().tm_hour
    is_peak = 1 if hour in (8,9,17,18) else 0
    features = [headway, speed, is_peak, priority, hist_delay]

    X = np.array([features])
    pred_ttc = float(model.predict(X)[0])

    if train_present and headway < 10:
        decision = '🟥'
        reason = 'Occupied'
    elif pred_ttc <= 40:
        decision = '🟩'
        reason = f'model_ttc={int(pred_ttc)}s'
    else:
        decision = '🟥'
        reason = f'model_ttc={int(pred_ttc)}s'

    real_time = datetime.now().strftime('%H:%M:%S')

    return {
        'real_time': real_time,
        'train_present': train_present,
        'headway': int(headway),
        'speed': int(speed),
        'priority': 'Passenger' if priority else 'Goods',
        'hist_delay': round(hist_delay,1),
        'current_hour': hour,
        'is_peak': bool(is_peak),
        'pred_ttc': int(pred_ttc),
        'decision': decision,
        'reason': reason
    }

@app.route('/')
def index():
    return render_template('index.html')

def send_data_periodically():
    while True:
        data = generate_sensor_data()
        socketio.emit('new_data', data)
        socketio.sleep(1)  # Send new data every second (real-time)

@socketio.on('connect')
def handle_connect():
    print('Client connected')
    socketio.start_background_task(send_data_periodically)

if __name__ == '__main__':
    socketio.run(app, debug=True, host='0.0.0.0', port=8000)

                                                                                                                                       