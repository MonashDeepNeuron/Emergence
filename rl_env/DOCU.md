worth to mention:

1. layout.  
    a. the pad size must be a multiple of the block size (0.2m), otherwise round() builds a grid whose cells don't line up with the pad.    
    b. current code handles only rectangl shape single target pad.    
    c. in theory, current code can deal with more than one targetpad, **still NEED TESTING**, only tested 2 layouts.  
    d. the name for rect target pads can only starts with **"target_pad_"**.  
    e. *to be added*.
  
2. ai  
    a. part from claude and chatGPT:  
        **_check_dropable()**, **_choose_drop_cell**, **_empty_cells_in_view** functions and **reset** method in env.py .   
        **_sync()** method in rover.py.  
    b. **roby_nearest_empty_cell_view** and **roby_nearest_empty_cell_drop ** in env.py
  
3. limitations  
    a. the limitations mentioned in layout.  
    b. changong the layout means the eng.py code also need to change.  
    c. the rover can NAUWT avoid crossing the materials, this is something to be fixed.  
    d. *to be added*

