package jp.jaxa.iss.kibo.rpc.defaultapk;

import jp.jaxa.iss.kibo.rpc.api.KiboRpcService;
import gov.nasa.arc.astrobee.Result;
import gov.nasa.arc.astrobee.types.Point;
import gov.nasa.arc.astrobee.types.Quaternion;

import android.content.Context;
import android.content.res.AssetManager;
import android.os.Build;
import android.util.Log;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.nio.channels.FileChannel;
import java.nio.charset.Charset;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.io.IOException;
import java.io.InputStream;
import java.util.Map;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

import org.opencv.aruco.Aruco;
import org.opencv.aruco.DetectorParameters;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.dnn.Net;
import org.opencv.features2d.*;
import org.opencv.core.*;
import org.opencv.aruco.Dictionary;
import org.opencv.calib3d.Calib3d;
import org.opencv.android.Utils;
import org.opencv.imgproc.Imgproc;
import org.opencv.dnn.Dnn;


import org.opencv.utils.Converters;

/**
 * Class meant to handle commands from the Ground Data System and execute them in Astrobee
 */

public class YourService extends KiboRpcService {
    final static String TEAM = "DVEXPLORERS";

    Map<String, GemLocation> gemLocations = new HashMap<>();

    @Override
    protected void runPlan1(){
        ArrayList<String> locationObjects = new ArrayList<String>();
        ArrayList<double[]> locationTranslation = new ArrayList<double[]>();
        long startTime = System.currentTimeMillis();
        Log.i(TEAM, "Mission Started at : " + startTime);

        api.startMission();

        // old pos 1
        moveTo(10.9d, -9.92284d, 5.195d, 0f, 0f, -0.707f, 0.707f);
        //new pos 1
        // moveTo(10.9d,-9.7d,4.92d, -0.092f, -0.092f, -0.701f,  0.701f);
        try {
            Thread.sleep(1200);
        } catch (InterruptedException e) {
            e.printStackTrace();
        }
        Mat image = api.getMatNavCam();

        Mat cameraMatrix = new Mat(3, 3, CvType.CV_64F);
        cameraMatrix.put(0, 0, api.getNavCamIntrinsics()[0]);
        Mat cameraCoefficients = new Mat(1, 5, CvType.CV_64F);
        cameraCoefficients.put(0, 0, api.getNavCamIntrinsics()[1]);
        cameraCoefficients.convertTo(cameraCoefficients, CvType.CV_64F);

        Mat undistortImg = new Mat();
        Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);

        // api.saveMatImage(undistortImg, "loc 1.png");

        Mat inputImage = undistortImg;

        // Call the function
        CropResult croppedImageResult = cropAroundArucoMarker(inputImage, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 1);
        Mat croppedImage = croppedImageResult.croppedImage;
        locationTranslation.add(croppedImageResult.distance);
        // api.saveMatImage(croppedImage, "loc 1 cropped.png");
        if (checkMakers(croppedImage)) {
            croppedImageResult = cropAroundArucoMarker(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 1);
            croppedImage = croppedImageResult.croppedImage;
        }
        Mat filteredImage = filterImage(croppedImage);
        api.saveMatImage(filteredImage, "loc 1 filtered.png");

        //Create Net kibomodel
        Net kiboModel = createModel("kibo25_v1.cfg", "kibo25_v2_best.weights");

        //detect objects at site 1
        ImgResult loc1Result = findObjects(filteredImage, kiboModel, false, 1, gemLocations);
        if (loc1Result.type=="tungtungtungsahur") {
            croppedImageResult = cropAroundArucoMarker(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 1);
            croppedImage = croppedImageResult.croppedImage;
            locationTranslation.add(croppedImageResult.distance);
            // api.saveMatImage(croppedImage, "loc 2 cropped.png");
            filteredImage = filterImage(croppedImage);
            api.saveMatImage(filteredImage, "loc 1 try two filtered.png");
            loc1Result = findObjects(filteredImage, kiboModel, false, 2, gemLocations);
        }
        api.setAreaInfo(1, loc1Result.type, loc1Result.numOccurrences);
        // api.se
        // locationObjects.add(loc1Result.type);

        // ____________________________________________________

        // moving to loc 2
        // old loc 2
        moveTo(10.9,-8.875,4.6,  0.500f, 0.500f, 0.500f, -0.500f);
        // gateway
        // moveTo(11,-9.45,5.05,  0.0f, -0.707f, 0.0f, 0.707f);
        // moveTo(11,-8.3,5.05,  0.0f, -0.707f, 0.0f, 0.707f);
        //new loc 2
        // moveTo(10.9,-8.3,5.05,  0.0f, -0.707f, 0.0f, 0.707f);
        try {
            Thread.sleep(2000);
        } catch (InterruptedException e) {
            e.printStackTrace();
        }

        image = api.getMatDockCam();
        Mat cameraMatrixDock = new Mat(3, 3, CvType.CV_64F);
        cameraMatrixDock.put(0, 0, api.getDockCamIntrinsics()[0]);
        Mat cameraCoefficientsDock = new Mat(1, 5, CvType.CV_64F);
        cameraCoefficientsDock.put(0, 0, api.getDockCamIntrinsics()[1]);
        cameraCoefficientsDock.convertTo(cameraCoefficientsDock, CvType.CV_64F);
        Calib3d.undistort(image, undistortImg, cameraMatrixDock, cameraCoefficientsDock);

        //save original image taken
        // api.saveMatImage(undistortImg, "loc 2.png");
        inputImage = undistortImg;


        // Call the function
        croppedImageResult = cropAroundArucoMarker(inputImage, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 2);
        croppedImage = croppedImageResult.croppedImage;
        locationTranslation.add(croppedImageResult.distance);
        if (checkMakers(croppedImage)) {
            croppedImageResult = cropAroundArucoMarker(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 2);
            croppedImage = croppedImageResult.croppedImage;
        }
        // api.saveMatImage(croppedImage, "loc 2 cropped.png");
        filteredImage = filterImage(croppedImage);
        api.saveMatImage(filteredImage, "loc 2 filtered.png");

        ImgResult loc2Result = findObjects(filteredImage, kiboModel, false, 2, gemLocations);
        if (loc2Result.type=="tungtungtungsahur") {
            croppedImageResult = cropAroundArucoMarker(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 2);
            croppedImage = croppedImageResult.croppedImage;
            locationTranslation.add(croppedImageResult.distance);
            // api.saveMatImage(croppedImage, "loc 2 cropped.png");
            filteredImage = filterImage(croppedImage);
            api.saveMatImage(filteredImage, "loc 2 try two filtered.png");
            loc2Result = findObjects(filteredImage, kiboModel, false, 2, gemLocations);
        }
        api.setAreaInfo(2, loc2Result.type, loc2Result.numOccurrences);
        // locationObjects.add(loc2Result.type);

        // ____________________________________________________

        // old loc 3
        moveTo(10.9,-7.925,4.6,  0.500f, 0.500f, 0.500f, -0.500f);
        //new loc 3
        // moveTo(10.9,-8.3,5.05,  0.0f, -0.707f, 0.0f, 0.707f);
//        try {
//            Thread.sleep(1200);
//        } catch (InterruptedException e) {
//            e.printStackTrace();
//        }


         image = api.getMatDockCam();
         Calib3d.undistort(image, undistortImg, cameraMatrixDock, cameraCoefficientsDock);
         api.saveMatImage(undistortImg, "loc 3.png");
         inputImage = undistortImg;


        // Call the function
        croppedImageResult = cropAroundArucoMarker(inputImage, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 3);
        croppedImage = croppedImageResult.croppedImage;
        locationTranslation.add(croppedImageResult.distance);
        if (checkMakers(croppedImage)) {
            croppedImageResult = cropAroundArucoMarker(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 3);
            croppedImage = croppedImageResult.croppedImage;
        }
        // api.saveMatImage(croppedImage, "loc 3 cropped.png");
        filteredImage = filterImage(croppedImage);
        api.saveMatImage(filteredImage, "loc 3 filtered.png");

        //detect objects
        ImgResult loc3Result = findObjects(filteredImage, kiboModel, false, 3, gemLocations);
        if (loc3Result.type=="tungtungtungsahur") {
            croppedImageResult = cropAroundArucoMarker(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 3);
            croppedImage = croppedImageResult.croppedImage;
            locationTranslation.add(croppedImageResult.distance);
            // api.saveMatImage(croppedImage, "loc 2 cropped.png");
            filteredImage = filterImage(croppedImage);
            api.saveMatImage(filteredImage, "loc 3 try two filtered.png");
            loc3Result = findObjects(filteredImage, kiboModel, false, 2, gemLocations);
        }
        api.setAreaInfo(3, loc3Result.type, loc3Result.numOccurrences);
        // locationObjects.add(loc3Result.type);

        // ____________________________________________________

        // move to loc 4
        moveTo(10.9,-6.8525,4.945,  0.000f, 0.000f, 0.000f, 1.000f);
        // waypoint
        // moveTo(10.9,-8.3,5.05,  0.0f, -0.707f, 0.0f, 0.707f);
        // moveTo(11.04,-6.8525,4.85,  0.000f, 0.000f, 0.000f, 1.000f);
        try {
            Thread.sleep(2000);
        } catch (InterruptedException e) {
            e.printStackTrace();
        }

        image = api.getMatDockCam();
        Calib3d.undistort(image, undistortImg, cameraMatrixDock, cameraCoefficientsDock);
        // api.saveMatImage(undistortImg, "loc 4.png");
        inputImage = undistortImg;
        // Call the function
        croppedImageResult = cropAroundArucoMarker(inputImage, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 4);
        croppedImage = croppedImageResult.croppedImage;
        locationTranslation.add(croppedImageResult.distance);
        // api.saveMatImage(croppedImage, "loc 4 cropped.png");
        if (checkMakers(croppedImage)) {
            croppedImageResult = cropAroundArucoMarker(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 4);
            croppedImage = croppedImageResult.croppedImage;
        }
        filteredImage = filterImage(croppedImage);
        api.saveMatImage(filteredImage, "loc 4 filtered.png");

        //detect objects at loc 4
        ImgResult loc4Result = findObjects(filteredImage, kiboModel, false, 4, gemLocations);
        if (loc4Result.type=="tungtungtungsahur") {
            croppedImageResult = cropAroundArucoMarker(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 4);
            croppedImage = croppedImageResult.croppedImage;
            locationTranslation.add(croppedImageResult.distance);
            // api.saveMatImage(croppedImage, "loc 2 cropped.png");
            filteredImage = filterImage(croppedImage);
            api.saveMatImage(filteredImage, "loc 4 try two filtered.png");
            loc4Result = findObjects(filteredImage, kiboModel, false, 2, gemLocations);
        }
        api.setAreaInfo(4, loc4Result.type, loc4Result.numOccurrences);
        // locationObjects.add(loc4Result.type);


        moveTo(11.143,-6.7607,4.77, 0f, 0f, 0.707f, 0.707f);
        api.reportRoundingCompletion();
        try {
            Thread.sleep(3000);
        } catch (InterruptedException e) {
            e.printStackTrace();
        }
        image = api.getMatNavCam();
        Log.i(TEAM, "Array: ");
        for (double[] arr: locationTranslation) {
            Log.i(TEAM, ""+arr[0]+" "+arr[1]);
        }
        Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
        // api.saveMatImage(undistortImg, "astronauts.png");
        inputImage = undistortImg;
        // Call the function
        croppedImageResult = cropAroundArucoMarker(inputImage, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), 3.8, -0.4, 0.5, 1.85, 5);
        croppedImage = croppedImageResult.croppedImage;

        // api.saveMatImage(croppedImage, "astronauts croppped.png");
        filteredImage = filterImage(croppedImage);
        api.saveMatImage(filteredImage, "astronauts filtered.png");

        //detect target object
        ImgResult targetResult = findObjects(filteredImage, kiboModel, true, 606, gemLocations);
        api.notifyRecognitionItem();
        Log.i(TEAM, "Target item: "+targetResult.type);

        String gemName = targetResult.type;
        GemLocation loc = gemLocations.get(gemName);
        int region = 0;

        if (loc != null) {
            region = loc.siteNumber;

            // loc.bbox is the Rect2d we stored for that gem:
            //   bbox.x      = the xcoordinate (in pixels) of the topleft corner of the box
            //   bbox.y      = the ycoordinate (in pixels) of the topleft corner of the box
            //   bbox.width  = the width (in pixels) of the detected gems bounding box
            //   bbox.height = the height (in pixels) of the detected gems bounding box
            Rect2d box = loc.bbox;
            Log.i(TEAM, String.format(
                    "Gem %s was at site %d (bbox: x=%.1f,y=%.1f,w=%.1f,h=%.1f)",
                    gemName, region, box.x, box.y, box.width, box.height
            ));
            // now you can navigate back to `site`
        } else {
            Log.w(TEAM, "No recorded location for gem " + gemName + "");
        }
//        int region = locationObjects.indexOf(targetResult.type);
        Log.i(TEAM, "Region to travel: "+region);
        moveTo(11.415,-6.7607,4.77, 0f, 0f, 0.707f, 0.707f);
        try {
            Thread.sleep(20000);
        } catch (InterruptedException e) {
             e.printStackTrace();
        }
        if (region==4) {
            moveTo(10.9,-6.8525,4.945,  0.000f, 0.000f, 1.000f, 0.000f);
            try {
                Thread.sleep(2500);
            } catch (InterruptedException e) {
                e.printStackTrace();
            }
            // moveTo(10.1,-6.8525-translation[0],4.945+translation[1],  0.000f, 0.000f, 1.000f, 0.000f);

            image = api.getMatNavCam();
            Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
            //image = api.getMatNavCam();
            // Calib3d.undistort(image, undistortImg1, cameraMatrix, cameraCoefficients);
            api.saveMatImage(undistortImg, "target nav.png");

            // image = api.getMatDockCam();
            // api.saveMatImage(image, "target dock.png");
            double[] translation = getTranslation(undistortImg, 4);
            Log.i(TEAM, "Translation to aruco: "+translation[0]+" "+translation[1]);
            relativeMoveTo(-0.5,-0.75*translation[0],+translation[1],  0.000f, 0.000f, 1.000f, 0.000f);
            try {
                Thread.sleep(1200);
            } catch (InterruptedException e) {
                e.printStackTrace();
            }
            image = api.getMatNavCam();
            Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
            api.saveMatImage(undistortImg, "target nav 2.png");
            api.takeTargetItemSnapshot();
        } else if (region==3) {
            moveTo(10.9,-7.925,4.6,  -0.500f, -0.500f, 0.500f, -0.500f);
            try {
                Thread.sleep(2500);
            } catch (InterruptedException e) {
                e.printStackTrace();
            }
            // moveTo(10.9+translation[0],-7.925-translation[1],4.4,  -0.500f, -0.500f, 0.500f, -0.500f);

            image = api.getMatNavCam();
            Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
            api.saveMatImage(undistortImg, "target nav.png");
            double[] translation = getTranslation(undistortImg, 3);
            Log.i(TEAM, "Translation to aruco: "+translation[0]+" "+translation[1]);
            relativeMoveTo(translation[0]*1.25, -translation[1], -0.27, -0.500f, -0.500f, 0.500f, -0.500f);
            try {
                Thread.sleep(1200);
            } catch (InterruptedException e) {
                e.printStackTrace();
            }
            image = api.getMatNavCam();
            Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
            api.saveMatImage(undistortImg, "target nav 2.png");
            api.takeTargetItemSnapshot();
        } else if (region==2) {
            moveTo(10.9,-8.875,4.6,  -0.500f, -0.500f, 0.500f, -0.500f);
            try {
                Thread.sleep(2500);
            } catch (InterruptedException e) {
                e.printStackTrace();
            }
            image = api.getMatNavCam();
            Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
            api.saveMatImage(undistortImg, "target nav.png");
            double[] translation = getTranslation(undistortImg, 2);
            Log.i(TEAM, "Translation to aruco: "+translation[0]+" "+translation[1]);
            relativeMoveTo(translation[0]*1.25, -translation[1], -0.27, -0.500f, -0.500f, 0.500f, -0.500f);
            try {
                Thread.sleep(1200);
            } catch (InterruptedException e) {
                e.printStackTrace();
            }
            image = api.getMatNavCam();
            Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
            api.saveMatImage(undistortImg, "target nav 2.png");
            api.takeTargetItemSnapshot();
        } else if (region==1) {
            moveTo(10.9d,-7.4d,5.35d,  0f, 0f, -0.707f, 0.707f);
            moveTo(10.9d, -9.92284d, 5.195d, 0f, 0f, -0.707f, 0.707f);
            //moveTo(10.9+translation[0], -9.95d, 5.195+translation[1], 0f, 0f, -0.707f, 0.707f);
            try {
                Thread.sleep(2500);
            } catch (InterruptedException e) {
                e.printStackTrace();
            }
            image = api.getMatNavCam();
            Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
            api.saveMatImage(undistortImg, "target nav.png");
            double[] translation = getTranslation(undistortImg, 1);
            Log.i(TEAM, "Translation to aruco: "+translation[0]+" "+translation[1]);
            relativeMoveTo(translation[0]*1.125, -0.15, translation[1], 0f, 0f, -0.707f, 0.707f);

            try {
                Thread.sleep(1200);
            } catch (InterruptedException e) {
                e.printStackTrace();
            }
            image = api.getMatNavCam();
            Calib3d.undistort(image, undistortImg, cameraMatrix, cameraCoefficients);
            api.saveMatImage(undistortImg, "target nav 2.png");
            api.takeTargetItemSnapshot();
        }
        api.takeTargetItemSnapshot(); //ends route

    }

    @Override
    protected void runPlan2(){
        // write your plan 2 here
    }

    @Override
    protected void runPlan3(){
        // write your plan 3 here
    }

    //MAIN FUNCTIONS
    private boolean checkMakers(Mat image) {
        DetectorParameters parameters = DetectorParameters.create();
        Mat ids = new Mat();
        List<Mat> corners = new ArrayList<>();
        Aruco.detectMarkers(image,  Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), corners, ids, parameters);
        if (ids.total()>1) return true;
        return false;
    }
    private void moveTo(Point point, Quaternion quaternion) {

        Log.i(TEAM, "Moving to destination : " + point.getX() + ", " + point.getY() + ", " + point.getZ());
        long startTime = System.currentTimeMillis();

        Result result = api.moveTo(point, quaternion, true);
        long endTime = System.currentTimeMillis();
        long elapsedTime = endTime - startTime;
        boolean success = result.hasSucceeded();

        if (success) Log.i(TEAM, "Movement succeeded in : " + elapsedTime/1000 + " seconds");
        else Log.i(TEAM, "Movement failed in : " + elapsedTime/1000 + " seconds");

        final int RETRY_MAX = 10;
        int retryCount = 1;
        while (!success && retryCount <= RETRY_MAX) {
            Log.i(TEAM, "[" + retryCount + "] " + "Calling movement function again...");
            startTime = System.currentTimeMillis();
            result = api.moveTo(point, quaternion, true);
            endTime = System.currentTimeMillis();
            elapsedTime = endTime - startTime;
            success = result.hasSucceeded();
            if (success) Log.i(TEAM, "[" + retryCount + "] " + "Movement succeeded in : " + elapsedTime/1000 + " seconds");
            else Log.i(TEAM, "[" + retryCount + "] " + "Movement failed in : " + elapsedTime/1000 + " seconds");
            retryCount++;
        }
    }
    private void relativeMoveTo(Point point, Quaternion quaternion) {

        Log.i(TEAM, "Moving to relative destination : " + point.getX() + ", " + point.getY() + ", " + point.getZ());
        long startTime = System.currentTimeMillis();

        Result result = api.relativeMoveTo(point, quaternion, true);
        long endTime = System.currentTimeMillis();
        long elapsedTime = endTime - startTime;
        boolean success = result.hasSucceeded();

        if (success) Log.i(TEAM, "Movement succeeded in : " + elapsedTime/1000 + " seconds");
        else Log.i(TEAM, "Movement failed in : " + elapsedTime/1000 + " seconds");

        final int RETRY_MAX = 10;
        int retryCount = 1;
        while (!success && retryCount <= RETRY_MAX) {
            Log.i(TEAM, "[" + retryCount + "] " + "Calling movement function again...");
            startTime = System.currentTimeMillis();
            result = api.relativeMoveTo(point, quaternion, true);
            endTime = System.currentTimeMillis();
            elapsedTime = endTime - startTime;
            success = result.hasSucceeded();
            if (success) Log.i(TEAM, "[" + retryCount + "] " + "Movement succeeded in : " + elapsedTime/1000 + " seconds");
            else Log.i(TEAM, "[" + retryCount + "] " + "Movement failed in : " + elapsedTime/1000 + " seconds");
            retryCount++;
        }
    }
    public static double[] getTranslation(Mat image, int item) {
        DetectorParameters parameters = DetectorParameters.create();
        Mat ids = new Mat();
        List<Mat> corners = new ArrayList<>();
        Aruco.detectMarkers(image, Aruco.getPredefinedDictionary(Aruco.DICT_5X5_250), corners, ids, parameters);

        Log.i(TEAM, "Total markers detected: " + ids.total());

        if (ids.total() > 0) { // this if statement is causing error needs to be fixed
            Mat markerCorners = null;
            org.opencv.core.Point center = new org.opencv.core.Point();
            double minYCoordinate = Double.MAX_VALUE;
            double maxYCoordinate = Double.MIN_VALUE;
            float[] data = new float[8];
            for (int i = 0; i < ids.total(); i++) {
                Mat markerCorners1 = corners.get(i);
                if (markerCorners1 == null || markerCorners1.empty()) {
                    Log.i(TEAM, "markerCorners1 is null or empty.");
                    continue; // Skip to the next iteration if null or empty
                }
                org.opencv.core.Point center1 = new org.opencv.core.Point();
                // Calculate center of the marker
                float[] data1 = new float[8];
                markerCorners1.get(0, 0, data1);
                for (int j = 0; j < data1.length; j += 2) {
                    center1.x += data1[j];
                    center1.y += data1[j + 1];
                }
                center1.x /= 4;
                center1.y /= 4;
                Log.i(TEAM, "the y value is: "+center1.y);
                if (item!=2) {
                    if (center1.y < minYCoordinate) {
                        Log.i(TEAM, "the if statement is running");
                        minYCoordinate = center1.y;
                        markerCorners = markerCorners1;
                        center = center1;
                        data = data1;
                    }
                } else {
                    if (center1.y > maxYCoordinate) {
                        Log.i(TEAM, "the if statement is running");
                        maxYCoordinate = center1.y;
                        markerCorners = markerCorners1;
                        center = center1;
                        data = data1;
                    }
                }
            }

            if (markerCorners == null || markerCorners.empty()) {
                Log.i(TEAM, "markerCorners is null or empty after processing.");
            }

            Point markerCenter = getMarkerCenter(markerCorners);
            //double markerSizeInPixels = getMarkerSizeInPixels(markerCorners);

            // Calculate the size of the marker
            double markerSizeInPixels = Math.sqrt(Math.pow(data[0] - data[4], 2) + Math.pow(data[1] - data[5], 2));
            double markerSizeInPixels1 = Math.sqrt(Math.pow(data[0] - data[2], 2) + Math.pow(data[1] - data[3], 2)); //new one i tested
            Log.i(TEAM, "This is markerSizeInPixels: "+markerSizeInPixels);
            Log.i(TEAM, "This is new markerSizeInPixels: "+markerSizeInPixels1);

            // Calculate pixel to meter conversion factor
            double pixelToMeter = 0.05 / markerSizeInPixels1;

            // Calculate the center of the paper
            // Point centerOfPaper = getCenterOfPaper(data, center, markerCorners, markerSizeInPixels);
            //   Point centerOfPaper1 = getCenterOfPaper1(data, markerCenter, markerSizeInPixels);
            Point centerOfPaper2 = getCenterOfPaper(data, markerCenter, markerCorners, markerSizeInPixels1); //new one i tested


            // Calculate the center of the image
            double imageCenterX = image.width() / 2.0;
            double imageCenterY = image.height() / 2.0;

            Log.i(TEAM, "This is the X numb for center of image: "+imageCenterX);
            Log.i(TEAM, "This is the Y numb for center of image: "+imageCenterY);

            // Log.i(TEAM, "This is the X numb for center of paper: "+centerOfPaper.getX());
            // Log.i(TEAM, "This is the Y numb for center of paper: "+centerOfPaper.getY());

            //    Log.i(TEAM, "This is the X numb for center of paper 1: "+centerOfPaper1.getX());
            //  Log.i(TEAM, "This is the Y numb for center of paper 1: "+centerOfPaper1.getY());

            Log.i(TEAM, "This is the X numb for center of paper 2: "+centerOfPaper2.getX());
            Log.i(TEAM, "This is the Y numb for center of paper 2: "+centerOfPaper2.getY());
            Log.i(TEAM, "This is the X numb for aruco: "+center.x);
            Log.i(TEAM, "This is the Y numb for auroc: "+center.y);

            // Calculate the distances in pixels
            double distanceX = center.x - imageCenterX;
            double distanceY = center.y - imageCenterY;

            Log.i(TEAM, "This is the X distance in pixels:"+distanceX);
            Log.i(TEAM, "This is the Y distance in pixels:"+distanceY);

            // Convert pixel distances to meters
            double distanceXInMeters = distanceX * pixelToMeter;
            double distanceYInMeters = distanceY * pixelToMeter;

            Log.i(TEAM, "This is the X distance in m:"+distanceXInMeters);
            Log.i(TEAM, "This is the Y distance in m:"+distanceYInMeters);

            return new double[]{distanceXInMeters, distanceYInMeters};
        }
        return new double[]{0,0};
    }

    public static CropResult cropAroundArucoMarker(Mat image, Dictionary arucoDict,
                                                   double leftSizeRatio, double rightSizeRatio,
                                                   double topSizeRatio, double bottomSizeRatio, int item) {
        DetectorParameters parameters = DetectorParameters.create();
        Mat ids = new Mat();
        List<Mat> corners = new ArrayList<>();
        Aruco.detectMarkers(image, arucoDict, corners, ids, parameters);

        Log.i(TEAM, "Total markers detected: " + ids.total());

        if (ids.total() > 0) { // this if statement is causing error needs to be fixed
            Mat markerCorners = null;
            org.opencv.core.Point center = new org.opencv.core.Point();
            double minYCoordinate = Double.MAX_VALUE;
            double maxYCoordinate = Double.MIN_VALUE;
            float[] data = new float[8];
            for (int i = 0; i < ids.total(); i++) {
                Mat markerCorners1 = corners.get(i);
                if (markerCorners1 == null || markerCorners1.empty()) {
                    Log.i(TEAM, "markerCorners1 is null or empty.");
                    continue; // Skip to the next iteration if null or empty
                }
                org.opencv.core.Point center1 = new org.opencv.core.Point();
                // Calculate center of the marker
                float[] data1 = new float[8];
                markerCorners1.get(0, 0, data1);
                for (int j = 0; j < data1.length; j += 2) {
                    center1.x += data1[j];
                    center1.y += data1[j + 1];
                }
                center1.x /= 4;
                center1.y /= 4;
                Log.i(TEAM, "the y value is: "+center1.y);

                if (item==2) {
                    if (center1.x < minYCoordinate) {
                        Log.i(TEAM, "the if statement is running");
                        minYCoordinate = center1.y;
                        markerCorners = markerCorners1;
                        center = center1;
                        data = data1;
                    }
                } else {
                    if (center1.x > maxYCoordinate) {
                        Log.i(TEAM, "the if statement is running");
                        maxYCoordinate = center1.y;
                        markerCorners = markerCorners1;
                        center = center1;
                        data = data1;
                    }
                }

            }

            if (markerCorners == null || markerCorners.empty()) {
                Log.i(TEAM, "markerCorners is null or empty after processing.");
            }
            /*if (ids.total() > 0) {
            Mat markerCorners = corners.get(0);

            // Calculate center of the marker
            org.opencv.core.Point center = new org.opencv.core.Point();
            float[] data = new float[8];
            markerCorners.get(0, 0, data);
            for (int i = 0; i < data.length; i += 2) {
                center.x += data[i];
                center.y += data[i + 1];
            }
            center.x /= 4;
            center.y /= 4;*/

            Point markerCenter = getMarkerCenter(markerCorners);
            //double markerSizeInPixels = getMarkerSizeInPixels(markerCorners);

            // Calculate the size of the marker
            double markerSizeInPixels = Math.sqrt(Math.pow(data[0] - data[4], 2) + Math.pow(data[1] - data[5], 2));




            // Calculate pixel to meter conversion factor
            double pixelToMeter = 0.05 / markerSizeInPixels;

            // Calculate the center of the paper
            Point centerOfPaper = getCenterOfPaper(data, markerCenter, markerCorners, markerSizeInPixels);


            // Calculate the center of the image
            double imageCenterX = image.width() / 2.0;
            double imageCenterY = image.height() / 2.0;

            // Calculate the distances in pixels
            double distanceX = centerOfPaper.getX() - imageCenterX;
            double distanceY = centerOfPaper.getY() - imageCenterY;

            // Convert pixel distances to meters
            double distanceXInMeters = distanceX * pixelToMeter;
            double distanceYInMeters = distanceY * pixelToMeter;

            // Calculate the size of the marker
            double markerSize = Math.sqrt(Math.pow(data[0] - data[4], 2) + Math.pow(data[1] - data[5], 2));

            // Calculate the rotation angle to align the marker upright
            double dx = data[0] - data[2];
            double dy = data[1] - data[3];
            double angle = Math.atan2(dy, dx) * 180 / Math.PI;


            angle = (angle + 360)%360;
            Log.i("ANGLE", angle+"");
            angle+=180;

            // Create rotation matrix
            Mat rotMat = Imgproc.getRotationMatrix2D(center, angle, 1.0);

            // Rotate the image
            Mat rotatedImage = new Mat();
            Imgproc.warpAffine(image, rotatedImage, rotMat, image.size());

            // Define the crop area based on marker size and specified ratios
            int cropX = (int) (center.x - leftSizeRatio * markerSize);
            int cropY = (int) (center.y - topSizeRatio * markerSize);
            int cropW = (int) ((leftSizeRatio + rightSizeRatio) * markerSize);
            int cropH = (int) ((topSizeRatio + bottomSizeRatio) * markerSize);

            // Ensure the crop area is within image bounds
            cropX = Math.max(0, cropX);
            cropY = Math.max(0, cropY);
            cropW = Math.min(cropW, rotatedImage.width() - cropX);
            cropH = Math.min(cropH, rotatedImage.height() - cropY);

            // Crop the rotated image
            Rect roi = new Rect(cropX, cropY, cropW, cropH);
            return new CropResult(new Mat(rotatedImage, roi), new double[]{distanceXInMeters, distanceYInMeters});
        } else {
            Log.i(TEAM, "No markers found in the image.");
            return new CropResult(image, new double[]{0,0});
        }
    }

    /**
     * @param inputImage   the frame to process
     * @param net          the loaded Darknet Net
     * @param isAstronaut  true if this image is of the astronaut holding a gem
     * @param siteNumber   14 for site images; ignored if isAstronaut==true
     * @return             the ImgResult (count + objectType) for either
     *                     landmarks or gem, depending on isAstronaut
     */
    public static ImgResult findObjects(
            Mat inputImage,
            Net net,
            boolean isAstronaut,
            int siteNumber,
            Map<String, GemLocation> gemLocations) {
        try {
            float confThreshold = 0.2f;
            float nmsThreshold  = 0.4f;
            List<String> outBlobNames = getOutputNames(net);

            if (inputImage.channels() == 1) {
                Imgproc.cvtColor(inputImage, inputImage, Imgproc.COLOR_GRAY2BGR);
            }

            Mat blob = Dnn.blobFromImage(
                    inputImage, 1/255.0, new Size(416, 416), new Scalar(0), true, false);
            net.setInput(blob);

            List<Mat> outputs = new ArrayList<>();
            net.forward(outputs, outBlobNames);

            int W = inputImage.cols(), H = inputImage.rows();
            List<Rect2d> boxes       = new ArrayList<>();
            List<Float>  confidences = new ArrayList<>();
            List<Integer> classIds   = new ArrayList<>();

            for (Mat output : outputs) {
                for (int i = 0; i < output.rows(); i++) {
                    Mat row = output.row(i);
                    MatOfFloat matRow = new MatOfFloat(row);
                    List<Float> det = matRow.toList();
                    List<Float> scores = det.subList(5, det.size());
                    int cid = argmax(scores);
                    float conf = scores.get(cid);
                    if (conf < confThreshold) continue;

                    int cx = (int)(det.get(0) * W),
                            cy = (int)(det.get(1) * H),
                            w  = (int)(det.get(2) * W),
                            h  = (int)(det.get(3) * H);
                    int x = cx - w/2, y = cy - h/2;

                    boxes.add(new Rect2d(x, y, w, h));
                    confidences.add(conf);
                    classIds.add(cid);
                }
            }

            // Non Maximum Supression (NMS)
            MatOfRect2d mBoxes  = new MatOfRect2d();
            mBoxes.fromList(boxes);
            MatOfFloat  mConfs  = new MatOfFloat(Converters.vector_float_to_Mat(confidences));
            MatOfInt    mIdx    = new MatOfInt();
            Dnn.NMSBoxes(mBoxes, mConfs, confThreshold, nmsThreshold, mIdx);

            // 11 classes:
            String[] classNames = {
                    "crystal","diamond","emerald",
                    "coin","compass","coral",
                    "fossil","key","letter","shell","treasure_box"
            };

            if (isAstronaut) {
                // Astronaut: return whichever gem (02) we see
                for (int idx : mIdx.toArray()) {
                    int cid = classIds.get(idx);
                    if (cid >= 0 && cid <= 2) {
                        return new ImgResult(1, classNames[cid]);
                    }
                }
                return new ImgResult(0, "none");
            } else {
                // Site image: record any gem first
                for (int idx : mIdx.toArray()) {
                    int cid = classIds.get(idx);
                    if (cid >= 0 && cid <= 2) {
                        gemLocations.put(
                                classNames[cid],
                                new GemLocation(siteNumber, boxes.get(idx))
                        );
                        break;
                    }
                }

                // Count landmarks (cid > 2)
                Map<Integer,Integer> counts = new HashMap<>();
                for (int idx : mIdx.toArray()) {
                    int cid = classIds.get(idx);
                    if (cid > 2) {
                        counts.put(cid, counts.getOrDefault(cid, 0) + 1);
                    }
                }

                // find most frequent landmark
                int bestCid   = -1;
                int bestCount = -1;          // use -1 so “0 hits everywhere” is still handled

                for (Map.Entry<Integer,Integer> entry : counts.entrySet()) {
                    int cid   = entry.getKey();
                    int count = entry.getValue();

                    /* strictly better – take it */
                    if (count > bestCount) {
                        bestCount = count;
                        bestCid   = cid;

                        /* tie – only switch if current champ is 7 and contender isn’t 7 */
                    } else if (count == bestCount && bestCid == 7 && cid != 7) {
                        bestCid = cid;       // prefer the non-7 class in a tie
                    }
                }

                // convert to name just like last year
                String objectType = "Unknown";
                if (bestCid != -1) {
                    objectType = classNames[bestCid];
                }
                return new ImgResult(bestCount, objectType);
            }

        } catch (Throwable e) {
            // fallback if anything goes wrong
            return new ImgResult(1, "tungtungtungsahur");
        }
    }



    private Net createModel(String cfgAssetName, String weightsAssetName){
        Context context = getApplicationContext();
        AssetManager am = context.getAssets();
        try {
            MatOfByte modelConfiguration = getMatOfByteFromAsset(context, cfgAssetName);
            MatOfByte modelWeights = getMatOfByteFromAsset(context, weightsAssetName);

            return Dnn.readNetFromDarknet(modelConfiguration, modelWeights);
        } catch (IOException e) {
            e.printStackTrace();
            return null;
        }

    }

    private Mat filterImage(Mat inputImage) {
        Mat sharpeningKernel = new Mat(3, 3, CvType.CV_32F);
        sharpeningKernel.put(0, 0, -1, -1, -1, -1, 9, -1, -1, -1, -1);
        Imgproc.filter2D(inputImage, inputImage, -1, sharpeningKernel);

        // Resize image
        //Mat resizedImage = new Mat();
        //Imgproc.resize(inputImage, resizedImage, new Size(), 4, 4, Imgproc.INTER_CUBIC);

        //normalize pixel values
        Mat normalizedImage = new Mat();
        Core.normalize(inputImage, normalizedImage, 0, 255, Core.NORM_MINMAX);

        // Apply binary threshold
        Mat thresholdedImage = new Mat();
        Imgproc.threshold(normalizedImage, thresholdedImage, 130, 255, Imgproc.THRESH_BINARY); //lowered thresh from 200->130
        return thresholdedImage;
    }


    //HELPER FUNCTIONS

    public static MatOfByte getMatOfByteFromAsset(Context context, String assetName) throws IOException {
        AssetManager am = context.getAssets();
        InputStream is = am.open(assetName);

        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        int nRead;
        byte[] data = new byte[1024];
        while ((nRead = is.read(data, 0, data.length)) != -1) {
            buffer.write(data, 0, nRead);
        }

        buffer.flush();
        byte[] byteArray = buffer.toByteArray();
        is.close();

        return new MatOfByte(byteArray);
    }

    private static int argmax(List<Float> list) {
        int maxIndex = -1;
        float maxValue = -Float.MAX_VALUE;
        for (int i = 0; i < list.size(); i++) {
            if (list.get(i) > maxValue) {
                maxValue = list.get(i);
                maxIndex = i;
            }
        }
        return maxIndex;
    }


    private static List<String> getOutputNames(Net net) {
        List<String> names = new ArrayList<>();
        List<Integer> outLayers = net.getUnconnectedOutLayers().toList();
        List<String> layersNames = net.getLayerNames();
        //outLayers.forEach(item -> names.add(layersNames.get(item - 1))); lambda not supported cuz kibo bad
        for (Integer item : outLayers) {
            names.add(layersNames.get(item - 1));
        }
        return names;
    }

    public static Point getMarkerCenter(Mat markerCorners) {
        double sumX = 0;
        double sumY = 0;

        for (int i = 0; i < markerCorners.rows(); i++) { //
            double[] data = markerCorners.get(i, 0);
            sumX += data[0];
            sumY += data[1];
        }

        return new Point(sumX / 4, sumY / 4, 0);
    }

    public static double getMarkerSizeInPixels(Mat markerCorners) {
        Log.i(TEAM, ""+markerCorners.size());
        Log.i(TEAM, ""+   markerCorners.size(0));
        double[] corner1 = markerCorners.get(0, 0); //this is not null but 2,3,4 are all null, therefore markercorners only has 1 row
        if (corner1 == null) {
            Log.i(TEAM, "1st corners is null.");
        }
        double[] corner2 = markerCorners.get(1, 0);
        if (corner2 == null) {
            Log.i(TEAM, "2nd corners is null.");
        }
        double[] corner3 = markerCorners.get(2, 0);
        if (corner3 == null) {
            Log.i(TEAM, "3rd corners is null.");
        }
        double[] corner4 = markerCorners.get(3, 0);
        if (corner4 == null) {
            Log.i(TEAM, "4th corners is null.");
        }

        if (corner1 == null || corner2 == null || corner3 == null || corner4 == null) {
            Log.i(TEAM, "One or more corners are null.");
        }

        double side1 = Math.hypot(corner2[0] - corner1[0], corner2[1] - corner1[1]);
        double side2 = Math.hypot(corner3[0] - corner2[0], corner3[1] - corner2[1]);

        return (side1 + side2) / 2.0;
    }

    public static Point getCenterOfPaper1(float[] data, Point markerCenter, double markerSizeInPixels) {
        // Calculate the vector from the first corner to the second corner
        double dx = data[0] - data[2];
        double dy = data[1] - data[3];
        double angle = Math.atan2(dy, dx);

        // Calculate the relative position of the center of the paper
        double offsetX = -markerSizeInPixels * 2;  // to the left
        double offsetY = markerSizeInPixels * 1;   // to the bottom

        // Rotate the offset by the angle of the marker
        double rotatedOffsetX = offsetX * Math.cos(angle) - offsetY * Math.sin(angle);
        double rotatedOffsetY = offsetX * Math.sin(angle) + offsetY * Math.cos(angle);

        // Calculate the center of the paper
        double centerOfPaperX = markerCenter.getX() + rotatedOffsetX;
        double centerOfPaperY = markerCenter.getY() + rotatedOffsetY;

        return new Point(centerOfPaperX, centerOfPaperY, 0);
    }


    public static Point getCenterOfPaper(float[] data, Point markerCenter, Mat markerCorners, double markerSizeInPixels) {
        // Calculate the angle of rotation of the marker
        double[] vector1 = markerCorners.get(1, 0);
        double[] vector0 = markerCorners.get(0, 0);
        //double angle = Math.atan2(vector1[1] - vector0[1], vector1[0] - vector0[0]);

        //
        // Calculate the rotation angle to align the marker upright
        double dx = data[0] - data[2];
        double dy = data[1] - data[3];
        double angle = Math.atan2(dy, dx) ;

        // Calculate the relative position of the center of the paper
        double offsetX = -markerSizeInPixels * 2.5;  // to the left
        double offsetY = markerSizeInPixels * 1.5;   // to the bottom

        // Rotate the offset by the angle of the marker
        double rotatedOffsetX = offsetX * Math.cos(angle) - offsetY * Math.sin(angle);
        double rotatedOffsetY = offsetX * Math.sin(angle) + offsetY * Math.cos(angle);

        // Calculate the center of the paper
        double centerOfPaperX = markerCenter.getX() + rotatedOffsetX;
        double centerOfPaperY = markerCenter.getY() + rotatedOffsetY;

        return new Point(centerOfPaperX, centerOfPaperY, 0);
    }
    //OUTPUT CLASS

    public static class ImgResult {
        private int numOccurrences;
        private String type;

        public ImgResult(int numOccurrences, String type) {
            this.numOccurrences = numOccurrences;
            this.type = type;
        }

        public int getNumOccurrences() {
            return numOccurrences;
        }

        public String getType() {
            return type;
        }
    }
    public static class CropResult {
        public Mat croppedImage;
        public double[] distance;
        public CropResult(Mat croppedImage, double[] distance) {
            this.croppedImage = croppedImage;
            this.distance = distance;
        }
    }
    static void writeFile(String path, String content) {
        FileOutputStream stream = null;
        try {
            stream = new FileOutputStream(new File(path));
            FileChannel fc = stream.getChannel();
            fc.write(Charset.defaultCharset().encode(content));
        } catch (IOException e) {
            Log.i(TEAM, "Failed to write file \"" + path
                    + "\". Exception is thrown: " + e);
        } finally {
            if (stream != null)
                try {
                    stream.close();
                } catch (IOException e) {
                    Log.i(TEAM, "Exception is thrown: " + e);
                }
        }
    }
    public static String getTempFileName(String extension)
    {
        if (!extension.startsWith("."))
            extension = "." + extension;
        try {
            File tmp = File.createTempFile("OpenCV", extension);
            String path = tmp.getAbsolutePath();
            tmp.delete();
            return path;
        } catch (IOException e) {
            Log.i(TEAM, "Failed to get temp file name. Exception is thrown: " + e);
        }
        return null;
    }

    @SuppressWarnings("unused")
    private void moveTo(double pt_x, double pt_y, double pt_z, float q_x, float q_y, float q_z, float q_w){
        moveTo(new Point(pt_x, pt_y, pt_z), new Quaternion(q_x, q_y, q_z, q_w));
    }
    private void relativeMoveTo(double pt_x, double pt_y, double pt_z, float q_x, float q_y, float q_z, float q_w){
        relativeMoveTo(new Point(pt_x, pt_y, pt_z), new Quaternion(q_x, q_y, q_z, q_w));
    }


}

class GemLocation {
    public final int siteNumber;
    public final Rect2d bbox;
    public GemLocation(int siteNumber, Rect2d bbox) {
        this.siteNumber = siteNumber;
        this.bbox = bbox;
    }
    @Override
    public String toString() {
        return String.format("site=%d, bbox=[x=%.1f,y=%.1f,w=%.1f,h=%.1f]",
                siteNumber, bbox.x, bbox.y, bbox.width, bbox.height);
    }
}