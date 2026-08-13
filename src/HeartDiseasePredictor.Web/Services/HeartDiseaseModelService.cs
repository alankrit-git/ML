using HeartDiseasePredictor.Web.Models;
using Microsoft.ML;

namespace HeartDiseasePredictor.Web.Services;

/// <summary>
/// Trains (or loads a cached) ML.NET binary classifier on the UCI Heart
/// Disease dataset and scores individual patients.
/// </summary>
public class HeartDiseaseModelService
{
    private readonly MLContext _mlContext;
    private readonly PredictionEngine<HeartDataInput, HeartDiseasePrediction> _predictionEngine;
    private readonly object _predictionLock = new();

    public HeartDiseaseModelService(IWebHostEnvironment env, ILogger<HeartDiseaseModelService> logger)
    {
        _mlContext = new MLContext(seed: 42);

        var dataPath = ResolveDataPath(env);
        var repoRoot = Directory.GetParent(Path.GetDirectoryName(dataPath)!)!.FullName;
        var modelDir = Path.Combine(repoRoot, "models");
        Directory.CreateDirectory(modelDir);
        var modelPath = Path.Combine(modelDir, "HeartDiseaseModel.zip");

        ITransformer model;
        if (File.Exists(modelPath))
        {
            logger.LogInformation("Loading cached model from {ModelPath}", modelPath);
            model = _mlContext.Model.Load(modelPath, out _);
        }
        else
        {
            logger.LogInformation("Training model from dataset at {DataPath}", dataPath);
            model = TrainAndEvaluate(dataPath, logger);
            _mlContext.Model.Save(model, null, modelPath);
            logger.LogInformation("Saved trained model to {ModelPath}", modelPath);
        }

        _predictionEngine = _mlContext.Model.CreatePredictionEngine<HeartDataInput, HeartDiseasePrediction>(model);
    }

    private static string ResolveDataPath(IWebHostEnvironment env)
    {
        var candidates = new[]
        {
            Path.Combine(env.ContentRootPath, "data", "heart.csv"),
            Path.Combine(env.ContentRootPath, "..", "..", "data", "heart.csv"),
            Path.Combine(AppContext.BaseDirectory, "data", "heart.csv"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "data", "heart.csv"),
        };

        foreach (var candidate in candidates)
        {
            var fullPath = Path.GetFullPath(candidate);
            if (File.Exists(fullPath))
            {
                return fullPath;
            }
        }

        throw new FileNotFoundException(
            "Could not locate data/heart.csv relative to the application content root or base directory.");
    }

    private ITransformer TrainAndEvaluate(string dataPath, ILogger logger)
    {
        var data = _mlContext.Data.LoadFromTextFile<HeartDataInput>(dataPath, separatorChar: ',', hasHeader: true);
        var split = _mlContext.Data.TrainTestSplit(data, testFraction: 0.2, seed: 42);

        var pipeline = _mlContext.Transforms.Categorical.OneHotEncoding("ChestPainTypeEncoded", "ChestPainType")
            .Append(_mlContext.Transforms.Categorical.OneHotEncoding("RestingEcgEncoded", "RestingEcg"))
            .Append(_mlContext.Transforms.Categorical.OneHotEncoding("StSlopeEncoded", "StSlope"))
            .Append(_mlContext.Transforms.Categorical.OneHotEncoding("ThalassemiaEncoded", "Thalassemia"))
            .Append(_mlContext.Transforms.Concatenate(
                "Features",
                "Age", "Sex", "RestingBloodPressure", "Cholesterol", "FastingBloodSugar",
                "MaxHeartRate", "ExerciseInducedAngina", "Oldpeak", "MajorVesselsCount",
                "ChestPainTypeEncoded", "RestingEcgEncoded", "StSlopeEncoded", "ThalassemiaEncoded"))
            .Append(_mlContext.Transforms.NormalizeMinMax("Features"))
            .Append(_mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: "Label", featureColumnName: "Features"));

        var trainedOnSplit = pipeline.Fit(split.TrainSet);
        var testPredictions = trainedOnSplit.Transform(split.TestSet);
        var metrics = _mlContext.BinaryClassification.Evaluate(testPredictions, labelColumnName: "Label");

        logger.LogInformation(
            "Model evaluation on held-out test set — Accuracy: {Accuracy:P2}, AUC: {Auc:P2}, F1 Score: {F1:P2}",
            metrics.Accuracy, metrics.AreaUnderRocCurve, metrics.F1Score);

        // Final deployed model is retrained on the full dataset.
        return pipeline.Fit(data);
    }

    public PredictResponse Predict(PredictRequest request)
    {
        var input = new HeartDataInput
        {
            Age = request.Age,
            Sex = request.Sex,
            ChestPainType = request.ChestPainType,
            RestingBloodPressure = request.RestingBloodPressure,
            Cholesterol = request.Cholesterol,
            FastingBloodSugar = request.FastingBloodSugar,
            RestingEcg = request.RestingEcg,
            MaxHeartRate = request.MaxHeartRate,
            ExerciseInducedAngina = request.ExerciseInducedAngina,
            Oldpeak = request.Oldpeak,
            StSlope = request.StSlope,
            MajorVesselsCount = request.MajorVesselsCount,
            Thalassemia = request.Thalassemia,
        };

        HeartDiseasePrediction prediction;
        // PredictionEngine is not thread-safe; this service is registered as a singleton.
        lock (_predictionLock)
        {
            prediction = _predictionEngine.Predict(input);
        }

        var riskLevel = prediction.Probability switch
        {
            < 0.4f => "Low",
            < 0.7f => "Moderate",
            _ => "High",
        };

        return new PredictResponse
        {
            HasHeartDisease = prediction.HasHeartDisease,
            Probability = prediction.Probability,
            RiskLevel = riskLevel,
        };
    }
}
