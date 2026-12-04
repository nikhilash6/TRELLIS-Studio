import {test} from 'node:test';
import assert from 'node:assert/strict';
import {cropFromPoints,validCrop} from '../web/reference-crop-geometry.js';
test('The full image preserves a portrait or landscape reference',()=>{
 assert.ok(validCrop([0,0,1,1],48,64,16));assert.ok(validCrop([0,0,1,1],64,48,16));
});
test('Rectangle drag works in every direction and stays in the image',()=>{
 assert.deepEqual(cropFromPoints([.8,.7],[.1,.2]),[.1,.2,.8,.7]);
 assert.deepEqual(cropFromPoints([-1,.2],[2,.9]),[0,.2,1,.9]);
});
test('Crops reject missing area, invalid coordinates and too few pixels',()=>{
 for(const crop of [[0,0,0,1],[0,0,1,0],[0,0,2,1],[NaN,0,1,1],[0,0,.1,1]])assert.equal(validCrop(crop,48,64,16),false);
 assert.equal(validCrop([0,.25,1,.75],48,64,16),true);
});
