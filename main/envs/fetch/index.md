# Fetch

The Fetch environments are based on the 7-DoF [Fetch Mobile Manipulator](https://www.robotandchisel.com/assets/papers/Fetch-and-Freight-Workshop-Paper.pdf) arm, with a two-fingered parallel gripper attached to it. The main environment tasks are the following:

* `FetchReach-v4`: Fetch has to move its end-effector to the desired goal position.
* `FetchPush-v4`: Fetch has to move a box by pushing it until it reaches a desired goal position.
* `FetchSlide-v4`: Fetch has to hit a puck across a long table such that it slides and comes to rest on the desired goal.
* `FetchPickAndPlace-v4`: Fetch has to pick up a box from a table using its gripper and move it to a desired goal above the table.


    <div class="env-grid">
        
                <a href="slide">
                    <div class="env-grid_\_cell">
                        <div class="cell_\_image-container">
                            <img src="../../_static/videos/fetch/slide.gif">
                        </div>
                        <div class="cell_\_title">
                            <span>Slide</span>
                        </div>
                    </div>
                </a>
            

                <a href="pick_and_place">
                    <div class="env-grid_\_cell">
                        <div class="cell_\_image-container">
                            <img src="../../_static/videos/fetch/pick_and_place.gif">
                        </div>
                        <div class="cell_\_title">
                            <span>Pick And Place</span>
                        </div>
                    </div>
                </a>
            

                <a href="reach">
                    <div class="env-grid_\_cell">
                        <div class="cell_\_image-container">
                            <img src="../../_static/videos/fetch/reach.gif">
                        </div>
                        <div class="cell_\_title">
                            <span>Reach</span>
                        </div>
                    </div>
                </a>
            

                <a href="push">
                    <div class="env-grid_\_cell">
                        <div class="cell_\_image-container">
                            <img src="../../_static/videos/fetch/push.gif">
                        </div>
                        <div class="cell_\_title">
                            <span>Push</span>
                        </div>
                    </div>
                </a>
            
    </div>
        
## Reference

If using the `Fetch` environments, please cite:

```bibtex
@misc{1802.09464,
  Author = {Matthias Plappert and Marcin Andrychowicz and Alex Ray and Bob McGrew and Bowen Baker and Glenn Powell and Jonas Schneider and Josh Tobin and Maciek Chociej and Peter Welinder and Vikash Kumar and Wojciech Zaremba},
  Title = {Multi-Goal Reinforcement Learning: Challenging Robotics Environments and Request for Research},
  Year = {2018},
  Eprint = {arXiv:1802.09464},
}
```
