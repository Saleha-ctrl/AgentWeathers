
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import TensorDataset, DataLoader


class LSTMModel(nn.Module):

    def __init__(self, input_size, hidden_size, num_layers):
        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 9)

    def forward(self, x):
        output, (hidden, cell) = self.lstm(x)

        output = output[:, -1, :]

        output = self.fc(output)

        return output


if __name__ == "__main__":

    # Load datasets
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    # Separate features and target
    target_columns = [
        "aqi_target",
        "temp_target",
        "precipitation_target",
        "rain_probability_target",
        "humidity_target",
        "uv_index_target",
        "wind_speed_target",
        "wind_direction_sin_target",
        "wind_direction_cos_target"
    ]

    X_train = train_df.drop(
        columns=["timestamp"] + target_columns + ["hour", "wind_direction"]
    )

    y_train = train_df[target_columns]

    X_val = val_df.drop(
        columns=["timestamp"] + target_columns + ["hour", "wind_direction"]
    )

    y_val = val_df[target_columns]

    # Scale input features
    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    y_scaler = MinMaxScaler()

    y_train_scaled = y_scaler.fit_transform(y_train)
    y_val_scaled = y_scaler.transform(y_val)

    model_df = pd.read_csv("data/processed/model_df.csv")
    model_df["timestamp"] = pd.to_datetime(model_df["timestamp"], utc=True)

    val_start = pd.to_datetime(val_df["timestamp"].iloc[0], utc=True)

    context_df = model_df[
        model_df["timestamp"] < val_start
    ].tail(24)

    X_context = context_df[X_train.columns]

    X_context_scaled = scaler.transform(X_context)

    # Add the previous 24 hours as validation context
    X_val_with_context = np.concatenate([X_context_scaled, X_val_scaled], axis=0)

    # Create 24-hour sequences
    def create_sequences(X, y, sequence_length=24):
        X_sequences = []
        y_sequences = []

        for i in range(sequence_length, len(X)):
            X_sequences.append(X[i-sequence_length:i])
            y_sequences.append(y[i-1])

        return np.array(X_sequences), np.array(y_sequences)

    # Convert tensors back to NumPy for sequence creation
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled)

    X_val_seq = []

    for i in range(24, len(X_val_with_context)):
        X_val_seq.append(X_val_with_context[i-24:i])

    X_val_seq = np.array(X_val_seq)
    y_val_seq = y_val_scaled

    # Convert sequences into PyTorch tensors

    x_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_seq, dtype=torch.float32)

    X_val_tensor = torch.tensor(X_val_seq, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_seq, dtype=torch.float32)


    # create datasets

    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    # create dataloader

    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    input_size = x_train_tensor.shape[2]
    hidden_size = 64
    num_layers = 1

    # creating object of class
    model = LSTMModel(input_size, hidden_size, num_layers)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 50

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for batch_x, batch_y in train_dataloader:

            optimizer.zero_grad()
            prediction = model(batch_x)
            loss = criterion(prediction, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_dataloader)

        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}")

    model.eval()

    val_pred = []
    val_actual = []

    with torch.no_grad():
        for batch_x, batch_y in val_dataloader:
            prediction = model(batch_x)
            val_pred.extend(prediction.numpy())
            val_actual.extend(batch_y.numpy())

    val_pred = y_scaler.inverse_transform(np.array(val_pred))
    val_actual = y_scaler.inverse_transform(np.array(val_actual))

    # Evaluate seven ordinary targets
    for i in range(7):

        mae = mean_absolute_error(val_actual[:, i], val_pred[:, i])
        rmse = np.sqrt(mean_squared_error(val_actual[:, i], val_pred[:, i]))
        r2 = r2_score(val_actual[:, i], val_pred[:, i])

        print(f"\nValidation {target_columns[i]}:")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)

    # Evaluate wind direction
    actual_direction = (
        np.degrees(np.arctan2(val_actual[:, 7], val_actual[:, 8])) + 360
    ) % 360

    predicted_direction = (
        np.degrees(np.arctan2(val_pred[:, 7], val_pred[:, 8])) + 360
    ) % 360

    circular_error = np.abs(
        (predicted_direction - actual_direction + 180) % 360 - 180
    )

    print("\nValidation WIND_DIRECTION:")
    print("Circular MAE:", circular_error.mean())
    print("Circular RMSE:", np.sqrt(np.mean(circular_error ** 2)))


    # ---------------- TEST EVALUATION ----------------

    # Separate test features and target
    X_test = test_df.drop(
        columns=["timestamp"] + target_columns + ["hour", "wind_direction"]
    )

    y_test = test_df[target_columns]

    # Scale test features using the existing training scaler
    X_test_scaled = scaler.transform(X_test)

    # Get 24 hours of context before the test period
    test_start = pd.to_datetime(test_df["timestamp"].iloc[0], utc=True)

    test_context_df = model_df[
        model_df["timestamp"] < test_start
    ].tail(24)

    X_test_context = test_context_df[X_train.columns]

    X_test_context_scaled = scaler.transform(X_test_context)

    # Combine context and test features
    X_test_with_context = np.concatenate(
        [X_test_context_scaled, X_test_scaled],
        axis=0
    )

    # Create test sequences
    X_test_seq = []

    for i in range(24, len(X_test_with_context)):
        X_test_seq.append(X_test_with_context[i-24:i])

    X_test_seq = np.array(X_test_seq)

    # Convert to tensors
    X_test_tensor = torch.tensor(
        X_test_seq,
        dtype=torch.float32
    )

    # Test evaluation
    test_pred = []

    model.eval()

    with torch.no_grad():
        for i in range(0, len(X_test_tensor), 32):

            batch_x = X_test_tensor[i:i+32]

            prediction = model(batch_x)

            test_pred.extend(prediction.numpy())

    # Convert predictions back to original scale
    test_pred = y_scaler.inverse_transform(np.array(test_pred))

    test_actual = y_test.values

    # Calculate metrics for seven ordinary targets
    for i in range(7):

        test_mae = mean_absolute_error(test_actual[:, i], test_pred[:, i])
        test_rmse = np.sqrt(mean_squared_error(test_actual[:, i], test_pred[:, i]))
        test_r2 = r2_score(test_actual[:, i], test_pred[:, i])

        print(f"\nLSTM Test Results - {target_columns[i]}:")
        print("Evaluated predictions:", len(test_actual))
        print("MAE:", test_mae)
        print("RMSE:", test_rmse)
        print("R2:", test_r2)

    # Calculate circular wind direction metrics
    actual_direction = (
        np.degrees(np.arctan2(test_actual[:, 7], test_actual[:, 8])) + 360
    ) % 360

    predicted_direction = (
        np.degrees(np.arctan2(test_pred[:, 7], test_pred[:, 8])) + 360
    ) % 360

    circular_error = np.abs(
        (predicted_direction - actual_direction + 180) % 360 - 180
    )

    print("\nLSTM Test Results - WIND_DIRECTION:")
    print("Evaluated predictions:", len(test_actual))
    print("Circular MAE:", circular_error.mean())
    print("Circular RMSE:", np.sqrt(np.mean(circular_error ** 2)))
