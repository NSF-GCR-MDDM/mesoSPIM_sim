from numba import njit
import numpy as np
import multiprocessing as mp
import tqdm
import uproot as up
import os
import h5py
import sys

global_trim_file_handles = {}
global_trim_paths = None

#################
##TRACK ROTATOR##
#################
#Takes lists of track coordinates (xs,ys,zs) and a desired rotation direction (given by u,v,w - we check for normalization inside)
#Returns track locations rotated to that direction. 
#The events from TRIM were all thrown in the (1,0,0) direction.
@njit
def getRotatedCoords(xs,ys,zs,u,v,w):
  norm = np.sqrt(u**2 + v**2 + w**2)
  if norm == 0:
    norm = 1
  u = u/norm
  v = v/norm
  w = w/norm

  sinThetaCutoff = 0.00000174532
  n = len(xs)

  xs_out = np.empty(n, dtype=np.float32)
  ys_out = np.empty(n, dtype=np.float32)
  zs_out = np.empty(n, dtype=np.float32)

  # Skip rotation if aligned with x-axis
  cosTheta = u
  if cosTheta > 1:
    cosTheta = 1
  elif cosTheta < -1:
    cosTheta = -1
  sinTheta = np.sqrt(1 - cosTheta * cosTheta)
  #Is there some issue if tracks are oriented nearly 180 degrees backward we haren't accounting for
  if sinTheta < sinThetaCutoff:
    if cosTheta > 0:
      return xs, ys, zs 
    else:
      return -xs, ys, -zs

  # Rotation axis (1,0,0) x (u,v,w)
  kx = 0.
  ky = float(w)
  kz = float(-v)
  k_norm = np.sqrt(ky*ky + kz*kz)
  ky /= k_norm
  kz /= k_norm

  for i in range(n):
    vx, vy, vz = xs[i], ys[i], zs[i]

    # v dot k
    dot = vy * ky + vz * kz

    # k cross v
    cross_x = 0
    cross_y = vz * kx - vx * kz  # = -vx * kz
    cross_z = vx * ky - vy * kx  # = vx * ky

    # Rodrigues
    xs_out[i] = vx * cosTheta + cross_x * sinTheta + kx * dot * (1 - cosTheta)
    ys_out[i] = vy * cosTheta + cross_y * sinTheta + ky * dot * (1 - cosTheta)
    zs_out[i] = vz * cosTheta + cross_z * sinTheta + kz * dot * (1 - cosTheta)

  return xs_out, ys_out, zs_out

####################################
##INIT MULTITHREADED TRACK SAMPLER##
####################################
def initTrackSampler(trim_paths):
  global global_trim_paths, global_trim_file_handles
  global_trim_paths = trim_paths
  global_trim_file_handles = {}
  for pdg, path in trim_paths.items():
    global_trim_file_handles[pdg] = h5py.File(path, 'r')

###############################
##MULTITHREADED TRACK SAMPLER##
###############################
def trackSampler(recoil):
  #Open the event, get the origin
  origin = recoil.origin  
  tracks_by_id = {t.track_id: t for t in recoil.tracks}

  #Step through the tracks
  for track in recoil.tracks:
    #Get index in the trim file
    trim_idx = track.trim_index

    #Get trim file
    trim_file = global_trim_file_handles[str(track.pdg)]

    #Get starting location
    if track.parent_track_id == 0:
      track.start_point = origin #[x,y,z], in nm
    else:
      track.start_point = tracks_by_id[track.parent_track_id].pka_endpoint 

    #Get vacancy clouds
    xs,ys,zs = trim_file["xs_nm"][trim_idx],trim_file["ys_nm"][trim_idx],trim_file["zs_nm"][trim_idx]
    end_x = np.array([trim_file["pka_endpoint_x_nm"][trim_idx]],dtype=np.float32)
    end_y = np.array([trim_file["pka_endpoint_y_nm"][trim_idx]],dtype=np.float32)
    end_z = np.array([trim_file["pka_endpoint_z_nm"][trim_idx]],dtype=np.float32)
    nVacs = trim_file["nVacs"][trim_idx]

    #Rotate vacancy clounds so pointed in target direction from default TRIM +1,0,0 direction
    rotated_xs, rotated_ys, rotated_zs = getRotatedCoords(xs,ys,zs,track.u,track.v,track.w)
    rotated_end_x,rotated_end_y,rotated_end_z = getRotatedCoords(end_x,end_y,end_z,track.u,track.v,track.w)

    #Offset vacancy clouds so starts at track.start_point instead of (0,0,0)
    offset_xs = rotated_xs + track.start_point[0]
    offset_ys = rotated_ys + track.start_point[1]
    offset_zs = rotated_zs + track.start_point[2]
    offset_end_x = rotated_end_x[0] + track.start_point[0]
    offset_end_y = rotated_end_y[0] + track.start_point[1]
    offset_end_z = rotated_end_z[0] + track.start_point[2]

    track.xs_nm = offset_xs
    track.ys_nm = offset_ys
    track.zs_nm = offset_zs
    track.nVacs = nVacs

    #Add pka_endpoint to track before moving on so we can access it on downstream tracks
    track.pka_endpoint = [offset_end_x,offset_end_y,offset_end_z]

  return recoil

###########
##MAIN FN##
###########
#Get trim paths
#Calculate xtal bounds
#Step through tracks, getting nonly energy an PDG code--store the energies in a dict indexed by PDG code
#Also store the inde
def generateTracks(recoils,bounds,config,buffer_um=100): #Bounds is in um
  #Get trim paths
  trimFolder = config["trim_params"]["trim_folder"]
  trimPaths = {}
  for trimFilename in os.listdir(trimFolder):
    if trimFilename.endswith(".h5"):
      pdgCode = trimFilename[:trimFilename.find(".")]
      trimPaths[pdgCode] = os.path.join(trimFolder,trimFilename)

  buffer_nm = buffer_um*1e3
  bounds_nm = [b*1e3 for b in bounds]

  bounds_nm[0] = bounds_nm[0]-buffer_nm
  bounds_nm[1] = bounds_nm[1]+buffer_nm
  bounds_nm[2] = bounds_nm[2]-buffer_nm
  bounds_nm[3] = bounds_nm[3]+buffer_nm
  bounds_nm[4] = bounds_nm[4]-buffer_nm
  bounds_nm[5] = bounds_nm[5]+buffer_nm

  #Make a subset of recoils to keep only those with origin in those bounds. Note we want to make a copy of these objects, 
  #we will append memory-heavy vacancy clouds and we don't want those to be stored in the original tree. We want to delete
  #those at the end
  recoils_in_bounds = []
  for r in recoils:
    if (r.origin[0]>bounds_nm[0] and r.origin[0]<bounds_nm[1]) and \
       (r.origin[1]>bounds_nm[2] and r.origin[1]<bounds_nm[3]) and  \
       (r.origin[2]>bounds_nm[4] and r.origin[2]<bounds_nm[5]):
      recoils_in_bounds.append(r)

  #Now do our multiprocessing call
  with mp.Pool(processes=mp.cpu_count()-1,initializer=initTrackSampler,initargs=(trimPaths,)) as pool:
    results = tqdm.tqdm(pool.imap_unordered(trackSampler, recoils_in_bounds, chunksize=50), total=len(recoils_in_bounds))
    recoils_in_bounds = list(results)
 
  return recoils_in_bounds
