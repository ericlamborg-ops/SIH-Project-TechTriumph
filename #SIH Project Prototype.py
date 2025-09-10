#SIH Project Prototype
#Team: TechTriumph
#Members: Soham Seth, Priyamjit Dey, Manjari Debnath, Shyamsundar Bera, Sayan Paramanik, Subhasish Sarkar
#Date: 11/05/2025
#Version: 1.0

# filename: realtime_ai_signal.py
import time, random, math, threading
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from joblib import dump, load
from collections import deque

# ---------- 1) Synthetic dataset creation (for demo/training) ----------
def gen_one_sample():
    # features: headway_sec, avg_speed_kmph, is_peak, priority (1=passenger), historic_delay_min
    headway = random.uniform(30, 600)        # seconds
    avg_speed = random.uniform(20, 90)       # kmph
    hour = random.randint(0,23)
    is_peak = 1 if hour in (8,9,17,18) else 0
    priority = random.choice([1,0])         # 1 passenger, 0 goods
    hist_delay = random.uniform(0, 15)      # minutes
    # target: time_to_clear_section (sec) - lower is better for keeping green
    base = max(20, 200 - 0.5*headway + 2*(15 - avg_speed) + 30*is_peak + (10 - priority*5) + hist_delay*2)
    noise = random.gauss(0, 10)
    ttc = max(5, base + noise)
    return [headway, avg_speed, is_peak, priority, hist_delay, ttc]

def build_training_data(n=2000):
    rows = [gen_one_sample() for _ in range(n)]
    df = pd.DataFrame(rows, columns=['headway','avg_speed','is_peak','priority','hist_delay','ttc'])
    return df

# Train a small model and save
def train_and_save_model(path='ttc_model.joblib'):
    df = build_training_data()
    X = df[['headway','avg_speed','is_peak','priority','hist_delay']].values
    y = df['ttc'].values
    m = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
    m.fit(X,y)
    dump(m, path)
    print("Model trained and saved.")
    return m

# ---------- 2) Real-time simulation / feature extraction ----------
class RealTimeSimulator:
    def __init__(self, model_path='ttc_model.joblib'):
        try:
            self.model = load(model_path)
        except:
            self.model = train_and_save_model(model_path)
        self.window = deque(maxlen=50)  # sliding window of recent events
        self.lock = threading.Lock()
        self.running = True

    def sensor_event(self):
        # generate a single sensor event
        # event: timestamp, train_present(bool), headway_sec, speed_kmph, priority, hist_delay_min
        train_present = random.choice([True, False, False])  # less frequent trains
        headway = random.uniform(20, 500) if train_present else random.uniform(200,800)
        speed = random.uniform(20,100) if train_present else random.uniform(30,80)
        priority = random.choice([1,0]) if train_present else 0
        hist_delay = random.uniform(0,15)
        ts = time.time()
        return dict(ts=ts, train_present=train_present, headway=headway, speed=speed,
                    priority=priority, hist_delay=hist_delay, hour=time.localtime().tm_hour)

    def feature_from_event(self, ev):
        return {
            'headway': ev['headway'],
            'avg_speed': ev['speed'],
            'is_peak': 1 if ev['hour'] in (8,9,17,18) else 0,
            'priority': ev['priority'],
            'hist_delay': ev['hist_delay']
        }

    def decision_engine(self, features):
        # safety hard rule
        if features.get('train_present') and features['headway'] < 10:
            return 'RED', 'occupied'
        # model predicts time to clear
        X = np.array([[features['headway'], features['avg_speed'], features['is_peak'], features['priority'], features['hist_delay']]])
        pred_ttc = float(self.model.predict(X)[0])
        # thresholding heuristic: if predicted ttc < 40 sec -> allow GREEN, else RED
        if pred_ttc <= 40 and not features.get('occupied', False):
            return '🟩', f'model_ttc={int(pred_ttc)}s'
        else:
            return '🟥', f'model_ttc={int(pred_ttc)}s'

    def run_loop(self, interval=1.0):
        # main real-time loop
        last_action = None
        stability_counter = 0
        try:
            while self.running:
                ev = self.sensor_event()
                feats = self.feature_from_event(ev)
                feats['train_present'] = ev['train_present']
                # occupancy check example
                feats['occupied'] = ev['train_present'] and feats['headway'] < 15
                action, reason = self.decision_engine(feats)
                # hysteresis: require 2 consecutive same decisions to flip
                if action == last_action:
                    stability_counter += 1
                else:
                    stability_counter = 1
                if stability_counter >= 2:
                    effective_action = action
                else:
                    effective_action = last_action if last_action is not None else action
                last_action = action
                # print log
                print(f"[{time.strftime('%H:%M:%S')}] train_present={ev['train_present']} headway={int(ev['headway'])}s speed={int(ev['speed'])}kp/h prio={feats['priority']} -> DECISION={effective_action} ({reason})")
                time.sleep(interval)
        except KeyboardInterrupt:
            self.running = False
            print("Stopped.")

if __name__ == "__main__":
    sim = RealTimeSimulator()
    sim.run_loop(0.8)
