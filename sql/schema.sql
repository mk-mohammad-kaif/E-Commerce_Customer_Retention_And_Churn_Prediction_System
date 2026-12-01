-- MySQL Schema for E-Commerce Customer Retention & Churn Prediction System
-- Aligned with SRS Section 8.1 Entities: Customer, Prediction, Prediction History

CREATE DATABASE IF NOT EXISTS ecommerce_churn;
USE ecommerce_churn;

CREATE TABLE IF NOT EXISTS Customer (
    CustomerID INT PRIMARY KEY,
    Churn TINYINT NOT NULL,
    Tenure DECIMAL(6, 2) NULL,
    PreferredLoginDevice VARCHAR(50) NULL,
    CityTier INT NULL,
    WarehouseToHome DECIMAL(6, 2) NULL,
    PreferredPaymentMode VARCHAR(50) NULL,
    Gender VARCHAR(20) NULL,
    HourSpendOnApp DECIMAL(6, 2) NULL,
    NumberOfDeviceRegistered INT NULL,
    PreferedOrderCat VARCHAR(50) NULL,
    SatisfactionScore INT NULL,
    MaritalStatus VARCHAR(30) NULL,
    NumberOfAddress INT NULL,
    Complain TINYINT NULL,
    OrderAmountHikeFromlastYear DECIMAL(6, 2) NULL,
    CouponUsed INT NULL,
    OrderCount INT NULL,
    DaySinceLastOrder DECIMAL(6, 2) NULL,
    CashbackAmount DECIMAL(10, 2) NULL
);

CREATE TABLE IF NOT EXISTS Prediction (
    PredictionID INT AUTO_INCREMENT PRIMARY KEY,
    CustomerID INT NULL,
    PredictionDateTime DATETIME NOT NULL,
    ChurnProbability DECIMAL(6, 4) NOT NULL,
    PredictedLabel VARCHAR(30) NOT NULL,
    ModelVersion VARCHAR(100) NOT NULL,
    RetentionStatus VARCHAR(30) NOT NULL DEFAULT 'Pending',
    CONSTRAINT fk_prediction_customer FOREIGN KEY (CustomerID) REFERENCES Customer(CustomerID)
        ON DELETE SET NULL ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS PredictionHistory (
    HistoryID INT AUTO_INCREMENT PRIMARY KEY,
    PredictionID INT NOT NULL,
    CustomerID INT NULL,
    ChurnProbability DECIMAL(6, 4) NOT NULL,
    PredictedLabel VARCHAR(30) NOT NULL,
    PredictionDateTime DATETIME NOT NULL,
    ModelVersion VARCHAR(100) NOT NULL,
    RetentionStatus VARCHAR(30) NOT NULL,
    CONSTRAINT fk_history_prediction FOREIGN KEY (PredictionID) REFERENCES Prediction(PredictionID)
        ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT fk_history_customer FOREIGN KEY (CustomerID) REFERENCES Customer(CustomerID)
        ON DELETE SET NULL ON UPDATE CASCADE
);
