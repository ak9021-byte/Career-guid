CREATE DATABASE IF NOT EXISTS career_guidence;

USE career_guidence;

CREATE TABLE IF NOT EXISTS students (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100),
    education VARCHAR(100),
    skills TEXT,
    mobile VARCHAR(15),
    email VARCHAR(100),
    careers TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

select * from students;