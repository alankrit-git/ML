using Microsoft.ML.Data;

namespace HeartDiseasePredictor.Web.Models;

/// <summary>
/// ML.NET training/inference schema. Column order matches data/heart.csv
/// (the UCI Heart Disease / Cleveland dataset).
/// </summary>
public class HeartDataInput
{
    [LoadColumn(0)]
    public float Age { get; set; }

    [LoadColumn(1)]
    public float Sex { get; set; }

    [LoadColumn(2)]
    public float ChestPainType { get; set; }

    [LoadColumn(3)]
    public float RestingBloodPressure { get; set; }

    [LoadColumn(4)]
    public float Cholesterol { get; set; }

    [LoadColumn(5)]
    public float FastingBloodSugar { get; set; }

    [LoadColumn(6)]
    public float RestingEcg { get; set; }

    [LoadColumn(7)]
    public float MaxHeartRate { get; set; }

    [LoadColumn(8)]
    public float ExerciseInducedAngina { get; set; }

    [LoadColumn(9)]
    public float Oldpeak { get; set; }

    [LoadColumn(10)]
    public float StSlope { get; set; }

    [LoadColumn(11)]
    public float MajorVesselsCount { get; set; }

    [LoadColumn(12)]
    public float Thalassemia { get; set; }

    [LoadColumn(13), ColumnName("Label")]
    public bool HasHeartDisease { get; set; }
}
